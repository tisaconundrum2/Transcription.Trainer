using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;
using Transcription.Trainer.Services;
using TorchSharp;
using static TorchSharp.torch;

namespace Transcription.Trainer;

public class Worker : BackgroundService
{
    private readonly ILogger<Worker> _logger;
    private readonly GrassmannConfig _config;
    private readonly Logging.TrainingDbLoggerProvider? _dbLogProvider;
    private readonly SamplePoolService _pool;
    private readonly CheckpointService _checkpoints;
    private readonly TrainingRunService _runs;
    private readonly MetricsService _metrics;
    private readonly BatchPreparationService _batches;
    private readonly IServiceScopeFactory _scopeFactory;

    internal static SystemMetrics? LatestMetrics;

    public Worker(
        ILogger<Worker> logger, GrassmannConfig config,
        SamplePoolService pool, CheckpointService checkpoints,
        TrainingRunService runs, MetricsService metrics,
        BatchPreparationService batches,
        IServiceScopeFactory scopeFactory,
        Logging.TrainingDbLoggerProvider? dbLogProvider = null)
    {
        _logger = logger;
        _config = config;
        _dbLogProvider = dbLogProvider;
        _pool = pool;
        _checkpoints = checkpoints;
        _runs = runs;
        _metrics = metrics;
        _batches = batches;
        _scopeFactory = scopeFactory;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        try
        {
            await TrainAsync(stoppingToken);
        }
        catch (Exception ex) when (!stoppingToken.IsCancellationRequested)
        {
            _logger.LogError(ex, "Training crashed: {Message}", ex.Message);
            if (_dbLogProvider is not null)
                await _dbLogProvider.FlushNowAsync();
            throw;
        }
    }

    private async Task TrainAsync(CancellationToken stoppingToken)
    {
        var deviceType = cuda.is_available() ? DeviceType.CUDA : DeviceType.CPU;
        var device = new Device(deviceType);
        _logger.LogInformation("Training device: {Device}", deviceType);

        var model = new GrassmannTranscriptionModel(_config);
        model.to(device);

        var optimizer = optim.AdamW(model.parameters(), _config.LearningRate, weight_decay: _config.WeightDecay);
        var ctcLoss = nn.CTCLoss(blank: CharTokenizer.Blank, reduction: nn.Reduction.Mean);

        int startEpoch = 1;
        double bestLoss = double.MaxValue;
        double bestValLoss = double.MaxValue;
        Guid runId = Guid.Empty;
        byte[]? cachedModelBytes = null;
        byte[]? cachedOptimizerBytes = null;
        int cachedEpoch = 0;

        if (!string.IsNullOrEmpty(_config.CorrelationId) && Guid.TryParse(_config.CorrelationId, out var corrGuid))
            runId = corrGuid;

        if (runId == Guid.Empty)
            runId = await _runs.CreateRunAsync(_config, stoppingToken);

        if (_dbLogProvider is not null)
            _dbLogProvider.RunId = runId;

        (Guid runId, int epoch, double bestLoss)? resumeInfo = null;
        if (!_config.FreshStart)
        {
            resumeInfo = await _checkpoints.TryResumeAsync(model, device, stoppingToken,
                checkpointId: _config.ResumeCheckpointId);
        }
        // Always rebuild optimizer — load_state_dict corrupts internal state on failure
        optimizer = optim.AdamW(model.parameters(), _config.LearningRate, weight_decay: _config.WeightDecay);
        if (resumeInfo is not null && !_config.ResumeCheckpointId.HasValue)
        {
            startEpoch = resumeInfo.Value.epoch + 1;
            bestLoss = resumeInfo.Value.bestLoss;
            _logger.LogInformation("Resumed from epoch {Epoch}, best loss={Loss:F4}",
                resumeInfo.Value.epoch, bestLoss);
        }

        startEpoch = Math.Max(startEpoch, _config.StartEpoch);
        // When branching, treat Epochs as additional epochs from startEpoch
        if (startEpoch > _config.Epochs)
            _config.Epochs = startEpoch + _config.Epochs - 1;

        _logger.LogInformation("Run {RunId} started — bs={BatchSize} lr={LR} epochs={Start}-{End} dataset={Dataset} resumeCp={CpId}",
            runId, _config.BatchSize, _config.LearningRate, startEpoch, _config.Epochs, _config.Dataset ?? "all", _config.ResumeCheckpointId?.ToString() ?? "none");

        await _runs.UpdateStatusAsync(runId, "running", startEpoch, bestLoss, stoppingToken);

        var totalSamples = await _pool.CountTrainableSamplesAsync(stoppingToken);
        _logger.LogInformation("Trainable samples: {Count}", totalSamples);
        int stepsPerEpoch = (int)Math.Ceiling((double)totalSamples / _config.BatchSize);

        await _pool.InitializeAsync(stoppingToken);

        int epoch = startEpoch;
        double epochLoss = 0;
        int batchCount = 0;
        int validBatchCount = 0;
        int globalBatch = 0;
        int consecutiveSkips = 0;

        model.train();
        var lr = GetLearningRate(epoch, batchCount, stepsPerEpoch);
        foreach (var pg in optimizer.ParamGroups)
            pg.LearningRate = lr;

        while (epoch <= _config.Epochs && !stoppingToken.IsCancellationRequested)
        {
            // Update LR every batch for smooth cosine decay
            lr = GetLearningRate(epoch, batchCount, stepsPerEpoch);
            foreach (var pg in optimizer.ParamGroups)
                pg.LearningRate = lr;

            var currentBatch = await _pool.TakeNextBatchAsync(stoppingToken);
            if (currentBatch is null) continue;

            using var scope = NewDisposeScope();
            var (melTensor, melLengths, targetTensor, targetLengths) = _batches.Prepare(currentBatch, device);

            if (globalBatch == 0)
            {
                _logger.LogInformation("DIAG mel: shape={Shape} min={Min:F4} max={Max:F4} mean={Mean:F4} hasNaN={Nan}",
                    string.Join("x", melTensor.shape), melTensor.min().item<float>(), melTensor.max().item<float>(),
                    melTensor.mean().item<float>(), melTensor.isnan().any().item<bool>());
                _logger.LogInformation("DIAG melLens: {Lens}", string.Join(",", melLengths.data<long>().ToArray().Take(8)));
                _logger.LogInformation("DIAG targetLens: {Lens}", string.Join(",", targetLengths.data<long>().ToArray().Take(8)));
            }

            var logProbs = model.forward(melTensor);
            var outputLengths = model.GetOutputLengths(melLengths).to(ScalarType.Int32);
            outputLengths = outputLengths.clamp(max: (int)logProbs.shape[0]);

            var tgtLens32 = targetLengths.to(ScalarType.Int32);
            var validMask = outputLengths.ge(tgtLens32);
            if (!validMask.all().item<bool>())
            {
                var validCount = (int)validMask.sum().item<long>();
                if (validCount == 0)
                {
                    batchCount++;
                    globalBatch++;
                    consecutiveSkips++;
                    if (consecutiveSkips == 1 || consecutiveSkips % 50 == 0)
                        _logger.LogWarning("Epoch {Epoch} batch {Batch}: skipped (all {Size} samples violate CTC constraint), {Skips} consecutive skips",
                            epoch, batchCount, currentBatch.Count, consecutiveSkips);
                    goto EndOfBatch;
                }
                var validIdx = validMask.nonzero().squeeze(-1);
                logProbs = logProbs.index_select(1, validIdx);
                outputLengths = outputLengths.index_select(0, validIdx);
                tgtLens32 = tgtLens32.index_select(0, validIdx);
                var validIndices = validIdx.data<long>().ToArray();
                var allTgtLens = targetLengths.data<long>().ToArray();
                var allTargetData = targetTensor.data<int>().ToArray();
                var newTargets = new List<int>();
                long offset = 0;
                for (int si = 0; si < allTgtLens.Length; si++)
                {
                    if (validIndices.Contains(si))
                        for (int ti = 0; ti < allTgtLens[si]; ti++)
                            newTargets.Add(allTargetData[offset + ti]);
                    offset += allTgtLens[si];
                }
                targetTensor = tensor(newTargets.ToArray(), dtype: ScalarType.Int32).to(device);
            }

            var loss = ctcLoss.forward(logProbs, targetTensor, outputLengths, tgtLens32);
            var lossVal = loss.item<float>();

            if (float.IsNaN(lossVal) || float.IsInfinity(lossVal))
            {
                batchCount++;
                globalBatch++;
                consecutiveSkips++;
                if (consecutiveSkips == 1 || consecutiveSkips % 50 == 0)
                    _logger.LogWarning("Epoch {Epoch} batch {Batch}: loss is {Loss}, {Skips} consecutive skips",
                        epoch, batchCount, lossVal, consecutiveSkips);

                // Free GPU memory from the failed batch before binary search
                scope.Dispose();

                var badIds = FindBadSamples(currentBatch, model, ctcLoss, device);
                if (badIds.Count > 0)
                {
                    await _pool.QuarantineSamplesAsync(badIds, stoppingToken);
                    _logger.LogWarning("Quarantined {Count} samples: {Ids}",
                        badIds.Count, string.Join(",", badIds));
                }

                goto EndOfBatch;
            }

            optimizer.zero_grad();
            loss.backward();
            nn.utils.clip_grad_norm_(model.parameters(), 1.0);
            optimizer.step();

            // Detect NaN weights — gradient explosion corrupted the model
            if (HasNaNParameters(model))
            {
                _logger.LogError("NaN detected in model parameters at epoch {Epoch} batch {Batch} — reloading last checkpoint",
                    epoch, batchCount + 1);

                // Always create a fresh model to avoid corrupted TorchSharp state
                model = new GrassmannTranscriptionModel(_config);
                model.to(device);
                optimizer = optim.AdamW(model.parameters(), _config.LearningRate, weight_decay: _config.WeightDecay);

                if (cachedModelBytes is not null)
                {
                    using (var ms = new MemoryStream(cachedModelBytes)) model.load(ms);
                    model.to(device);
                    // Fresh optimizer — state dict keys reference old parameter addresses
                    optimizer = optim.AdamW(model.parameters(), lr, weight_decay: _config.WeightDecay);
                    _logger.LogInformation("Recovered from in-memory checkpoint (epoch {Epoch})", cachedEpoch);
                    epoch = cachedEpoch;
                }
                else
                {
                    _logger.LogWarning("No in-memory checkpoint — starting from scratch");
                    epoch = 1;
                    bestLoss = double.MaxValue;
                }
                epochLoss = 0;
                batchCount = 0;
                validBatchCount = 0;
                consecutiveSkips = 0;
                lr = GetLearningRate(epoch, batchCount, stepsPerEpoch);
                foreach (var pg in optimizer.ParamGroups)
                    pg.LearningRate = lr;
                continue;
            }

            if (consecutiveSkips > 0)
            {
                _logger.LogInformation("Epoch {Epoch} batch {Batch}: training resumed after {Skips} skipped batches",
                    epoch, batchCount + 1, consecutiveSkips);
                consecutiveSkips = 0;
            }

            epochLoss += lossVal;
            batchCount++;
            validBatchCount++;
            globalBatch++;

            if (batchCount <= 3 || batchCount % 50 == 0)
            {
                _logger.LogInformation("Epoch {Epoch} batch {Batch}/{Total} loss={Loss:F4}",
                    epoch, batchCount, stepsPerEpoch, lossVal);

                if (batchCount % 50 == 0)
                {
                    var runningAvg = epochLoss / validBatchCount;
                    LatestMetrics = _metrics.Collect(_pool);
                    await _runs.UpdateProgressAsync(runId, epoch, batchCount, stepsPerEpoch, runningAvg, LatestMetrics, stoppingToken);
                    await _runs.SaveBatchLossAsync(runId, epoch, batchCount, lossVal, lr, stoppingToken);
                }

                // Safety checkpoint every 500 batches
                if (batchCount % 500 == 0)
                {
                    var runAvg = epochLoss / validBatchCount;
                    // In-memory snapshot for instant NaN recovery
                    using (var ms = new MemoryStream()) { model.save(ms); cachedModelBytes = ms.ToArray(); }
                    using (var ms = new MemoryStream()) { using var w = new BinaryWriter(ms); ((TorchSharp.Modules.OptimizerHelper)optimizer).save_state_dict(w); w.Flush(); cachedOptimizerBytes = ms.ToArray(); }
                    cachedEpoch = epoch;
                    // Also persist to DB
                    await _checkpoints.SaveAsync(model, optimizer, runId, epoch, runAvg, lr,
                        batchCount, batchCount * _config.BatchSize, false, stoppingToken);
                    _logger.LogInformation("Safety checkpoint at epoch {Epoch} batch {Batch}", epoch, batchCount);
                }
            }

            EndOfBatch:

            if (batchCount >= stepsPerEpoch)
            {
                var avgLoss = validBatchCount > 0 ? epochLoss / validBatchCount : double.NaN;

                var valLoss = await ComputeValidationLossAsync(model, ctcLoss, device, stoppingToken);

                _logger.LogInformation("Epoch {Epoch}/{Total} complete \u2014 train={Loss:F4} val={Val:F4} lr={Lr:E2} ({Valid}/{Batches} valid)",
                    epoch, _config.Epochs, avgLoss, valLoss ?? double.NaN, lr, validBatchCount, batchCount);

                bool isBest = valLoss.HasValue
                    ? valLoss.Value < bestValLoss
                    : !double.IsNaN(avgLoss) && avgLoss < bestLoss;
                if (isBest)
                {
                    bestLoss = double.IsNaN(avgLoss) ? bestLoss : Math.Min(bestLoss, avgLoss);
                    if (valLoss.HasValue) bestValLoss = valLoss.Value;
                }

                await _checkpoints.SaveAsync(model, optimizer, runId, epoch, avgLoss, lr,
                    batchCount, batchCount * _config.BatchSize, isBest, stoppingToken, valLoss);
                await _runs.UpdateStatusAsync(runId, "running", epoch, bestLoss, stoppingToken,
                    bestValLoss < double.MaxValue ? bestValLoss : null);

                epoch++;
                epochLoss = 0;
                batchCount = 0;
                validBatchCount = 0;
            }
        }

        var finalStatus = stoppingToken.IsCancellationRequested ? "stopped" : "completed";
        await _runs.UpdateStatusAsync(runId, finalStatus, _config.Epochs, bestLoss, stoppingToken);
        _logger.LogInformation("Training {Status} — epochs {Start}-{End}, best loss={Loss:F4}",
            finalStatus, startEpoch, epoch - 1, bestLoss);
    }

    private List<string> FindBadSamples(List<Sample> batch, GrassmannTranscriptionModel model, nn.Module ctcLoss, Device device)
    {
        var badIds = new List<string>();
        var queue = new Queue<List<Sample>>();
        queue.Enqueue(batch);

        while (queue.Count > 0)
        {
            var chunk = queue.Dequeue();
            if (chunk.Count == 0) continue;

            using var scope = NewDisposeScope();
            var (mel, melLens, targets, targetLens) = _batches.Prepare(chunk, device);
            var logProbs = model.forward(mel);
            var outLens = model.GetOutputLengths(melLens).to(ScalarType.Int32);
            outLens = outLens.clamp(max: (int)logProbs.shape[0]);
            var tgtLens32 = targetLens.to(ScalarType.Int32);
            var loss = ((TorchSharp.Modules.CTCLoss)ctcLoss).forward(logProbs, targets, outLens, tgtLens32);
            var val = loss.item<float>();

            if (!float.IsNaN(val) && !float.IsInfinity(val)) continue;

            if (chunk.Count == 1)
            {
                badIds.Add(chunk[0].Id);
                continue;
            }

            int mid = chunk.Count / 2;
            queue.Enqueue(chunk.GetRange(0, mid));
            queue.Enqueue(chunk.GetRange(mid, chunk.Count - mid));
        }

        return badIds;
    }

    private static bool HasNaNParameters(nn.Module model)
    {
        foreach (var p in model.parameters())
        {
            if (p.isnan().any().item<bool>())
                return true;
        }
        return false;
    }

    private async Task<double?> ComputeValidationLossAsync(
        GrassmannTranscriptionModel model, nn.Module ctcLoss, Device device, CancellationToken ct)
    {
        try
        {
            await using var scope = _scopeFactory.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

            // Deterministic 5% validation split: samples whose ID hash lands in bucket 0 of 20
            var allIds = await db.Samples
                .Where(s => s.Trainable)
                .Select(s => s.Id)
                .ToListAsync(ct);
            var valIds = allIds.Where(id => ((uint)id.GetHashCode()) % 20 == 0).ToList();

            if (valIds.Count == 0) return null;

            // Cap at 2000 samples to keep eval fast
            if (valIds.Count > 2000)
                valIds = valIds.Take(2000).ToList();

            var valSamples = await db.Samples
                .Where(s => valIds.Contains(s.Id))
                .AsNoTracking()
                .ToListAsync(ct);

            _logger.LogInformation("Validation: evaluating {Count} samples", valSamples.Count);

            model.eval();
            double totalLoss = 0;
            int validBatches = 0;

            using (no_grad())
            {
                for (int i = 0; i < valSamples.Count; i += _config.BatchSize)
                {
                    var batch = valSamples.GetRange(i, Math.Min(_config.BatchSize, valSamples.Count - i));
                    using var valScope = NewDisposeScope();

                    var (mel, melLens, targets, targetLens) = _batches.Prepare(batch, device);
                    var logProbs = model.forward(mel);
                    var outLens = model.GetOutputLengths(melLens).to(ScalarType.Int32);
                    outLens = outLens.clamp(max: (int)logProbs.shape[0]);
                    var tgtLens32 = targetLens.to(ScalarType.Int32);

                    var validMask = outLens.ge(tgtLens32);
                    if (!validMask.all().item<bool>())
                    {
                        var validCount = (int)validMask.sum().item<long>();
                        if (validCount == 0) continue;
                        var validIdx = validMask.nonzero().squeeze(-1);
                        logProbs = logProbs.index_select(1, validIdx);
                        outLens = outLens.index_select(0, validIdx);
                        tgtLens32 = tgtLens32.index_select(0, validIdx);
                        var validIndices = validIdx.data<long>().ToArray();
                        var allTgtLens = targetLens.data<long>().ToArray();
                        var allTargetData = targets.data<int>().ToArray();
                        var newTargets = new List<int>();
                        long offset = 0;
                        for (int si = 0; si < allTgtLens.Length; si++)
                        {
                            if (validIndices.Contains(si))
                                for (int ti = 0; ti < allTgtLens[si]; ti++)
                                    newTargets.Add(allTargetData[offset + ti]);
                            offset += allTgtLens[si];
                        }
                        targets = tensor(newTargets.ToArray(), dtype: ScalarType.Int32).to(device);
                    }

                    var loss = ((TorchSharp.Modules.CTCLoss)ctcLoss).forward(logProbs, targets, outLens, tgtLens32);
                    var lossVal = loss.item<float>();

                    if (!float.IsNaN(lossVal) && !float.IsInfinity(lossVal))
                    {
                        totalLoss += lossVal;
                        validBatches++;
                    }
                }
            }

            model.train();

            if (validBatches == 0) return null;
            var avgVal = totalLoss / validBatches;
            _logger.LogInformation("Validation loss: {ValLoss:F4} ({Batches} batches)", avgVal, validBatches);
            return avgVal;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Validation failed, skipping: {Message}", ex.Message);
            model.train();
            return null;
        }
    }

    private double GetLearningRate(int epoch, int batch, int stepsPerEpoch)
    {
        int warmupSteps = _config.WarmupEpochs * stepsPerEpoch;
        int totalSteps = _config.Epochs * stepsPerEpoch;
        int globalStep = (epoch - 1) * stepsPerEpoch + batch;

        if (globalStep <= warmupSteps)
            return _config.LearningRate * globalStep / Math.Max(warmupSteps, 1);

        double progress = (double)(globalStep - warmupSteps) / Math.Max(totalSteps - warmupSteps, 1);
        return _config.LearningRate * 0.5 * (1 + Math.Cos(Math.PI * progress));
    }
}
