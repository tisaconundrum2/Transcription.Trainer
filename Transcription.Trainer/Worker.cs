using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;
using TorchSharp;
using static TorchSharp.torch;

namespace Transcription.Trainer;

public class Worker : BackgroundService
{
    private readonly IServiceScopeFactory _scopeFactory;
    private readonly ILogger<Worker> _logger;
    private readonly GrassmannConfig _config;

    public Worker(IServiceScopeFactory scopeFactory, ILogger<Worker> logger, IConfiguration configuration)
    {
        _scopeFactory = scopeFactory;
        _logger = logger;
        _config = new GrassmannConfig();
        configuration.GetSection("Training").Bind(_config);
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var deviceType = cuda.is_available() ? DeviceType.CUDA : DeviceType.CPU;
        var device = new Device(deviceType);
        _logger.LogInformation("Training device: {Device}", deviceType);

        var model = new GrassmannTranscriptionModel(_config);
        model.to(device);

        var optimizer = optim.AdamW(model.parameters(), _config.LearningRate, weight_decay: _config.WeightDecay);
        var ctcLoss = nn.CTCLoss(blank: CharTokenizer.Blank, reduction: nn.Reduction.Mean);

        // Try to resume from latest checkpoint
        int startEpoch = 1;
        double bestLoss = double.MaxValue;
        int runId = 0;

        var resumeInfo = await TryResumeAsync(model, optimizer, device, stoppingToken);
        if (resumeInfo is not null)
        {
            startEpoch = resumeInfo.Value.epoch + 1;
            bestLoss = resumeInfo.Value.bestLoss;
            runId = resumeInfo.Value.runId;
            _logger.LogInformation("Resumed from epoch {Epoch}, best loss={Loss:F4}, run={RunId}",
                resumeInfo.Value.epoch, bestLoss, runId);
        }

        if (runId == 0)
            runId = await CreateTrainingRunAsync(stoppingToken);

        await UpdateRunStatusAsync(runId, "running", startEpoch, bestLoss, stoppingToken);

        var totalSamples = await CountTrainableSamplesAsync(stoppingToken);
        _logger.LogInformation("Trainable samples: {Count}", totalSamples);
        int stepsPerEpoch = (int)Math.Ceiling((double)totalSamples / _config.BatchSize);

        for (int epoch = startEpoch; epoch <= _config.Epochs && !stoppingToken.IsCancellationRequested; epoch++)
        {
            model.train();
            double epochLoss = 0;
            int batchCount = 0;

            var lr = GetLearningRate(epoch);
            foreach (var pg in optimizer.ParamGroups)
                pg.LearningRate = lr;

            // Double-buffer: prefetch next batch from DB while GPU trains on current
            Task<List<Sample>?> prefetchTask = null!;
            var batchEnumerator = LoadBatchesAsync(_config.BatchSize, stoppingToken).GetAsyncEnumerator(stoppingToken);

            // Prime the first batch
            List<Sample>? currentBatch = await batchEnumerator.MoveNextAsync() ? batchEnumerator.Current : null;

            while (currentBatch is not null && !stoppingToken.IsCancellationRequested)
            {
                // Start prefetching next batch in background
                prefetchTask = Task.Run(async () =>
                    await batchEnumerator.MoveNextAsync() ? batchEnumerator.Current : null, stoppingToken);

                using var scope = NewDisposeScope();

                var (melTensor, melLengths, targetTensor, targetLengths) = PrepareBatch(currentBatch, device);

                // Diagnostic logging on first batch
                if (batchCount == 0)
                {
                    _logger.LogInformation("DIAG mel: shape={Shape} min={Min:F4} max={Max:F4} mean={Mean:F4} hasNaN={Nan}",
                        string.Join("x", melTensor.shape), melTensor.min().item<float>(), melTensor.max().item<float>(),
                        melTensor.mean().item<float>(), melTensor.isnan().any().item<bool>());
                    _logger.LogInformation("DIAG melLens: {Lens}", string.Join(",", melLengths.data<long>().ToArray().Take(8)));
                    _logger.LogInformation("DIAG targetLens: {Lens}", string.Join(",", targetLengths.data<long>().ToArray().Take(8)));
                    _logger.LogInformation("DIAG targets min={Min} max={Max} count={Count}",
                        targetTensor.min().item<int>(), targetTensor.max().item<int>(), targetTensor.shape[0]);
                }

                var logProbs = model.forward(melTensor);
                var outputLengths = model.GetOutputLengths(melLengths).to(ScalarType.Int32);

                var maxT = (int)logProbs.shape[0];
                outputLengths = outputLengths.clamp(max: maxT);

                // Diagnostic logging on first batch
                if (batchCount == 0)
                {
                    _logger.LogInformation("DIAG logProbs: shape={Shape} min={Min:F4} max={Max:F4} hasNaN={Nan} hasInf={Inf}",
                        string.Join("x", logProbs.shape), logProbs.min().item<float>(), logProbs.max().item<float>(),
                        logProbs.isnan().any().item<bool>(), logProbs.isinf().any().item<bool>());
                    _logger.LogInformation("DIAG outputLens: {Lens} maxT={MaxT}",
                        string.Join(",", outputLengths.data<int>().ToArray().Take(8)), maxT);
                }

                // Filter out samples where CTC constraint is violated: output_len must be >= target_len
                var tgtLens32 = targetLengths.to(ScalarType.Int32);
                var validMask = outputLengths.ge(tgtLens32);
                if (!validMask.all().item<bool>())
                {
                    var validCount = (int)validMask.sum().item<long>();
                    if (validCount == 0)
                    {
                        batchCount++;
                        currentBatch = await prefetchTask;
                        continue;
                    }
                    // CTC uses flat targets — recompute for valid samples only
                    var validIdx = validMask.nonzero().squeeze(-1);
                    logProbs = logProbs.index_select(1, validIdx);
                    outputLengths = outputLengths.index_select(0, validIdx);
                    tgtLens32 = tgtLens32.index_select(0, validIdx);
                    // Rebuild flat targets for valid samples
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
                    currentBatch = await prefetchTask;
                    continue;
                }

                optimizer.zero_grad();
                loss.backward();
                nn.utils.clip_grad_norm_(model.parameters(), 5.0);
                optimizer.step();

                epochLoss += lossVal;
                batchCount++;

                if (batchCount <= 3 || batchCount % 50 == 0)
                {
                    _logger.LogInformation("Epoch {Epoch} batch {Batch}/{Total} loss={Loss:F4}",
                        epoch, batchCount, stepsPerEpoch, lossVal);

                    // Update DB with intra-epoch progress every 50 batches
                    if (batchCount % 50 == 0)
                    {
                        var runningAvg = epochLoss / batchCount;
                        await UpdateRunProgressAsync(runId, epoch, batchCount, stepsPerEpoch, runningAvg, stoppingToken);
                    }
                }

                // Await the prefetched batch (should already be ready by now)
                currentBatch = await prefetchTask;
            }

            await batchEnumerator.DisposeAsync();

            var avgLoss = batchCount > 0 ? epochLoss / batchCount : 0;
            _logger.LogInformation("Epoch {Epoch}/{Total} complete — avg loss={Loss:F4} lr={Lr:E2}",
                epoch, _config.Epochs, avgLoss, lr);

            bool isBest = avgLoss < bestLoss;
            if (isBest) bestLoss = avgLoss;

            await SaveCheckpointAsync(model, optimizer, runId, epoch, avgLoss, lr,
                batchCount, batchCount * _config.BatchSize, isBest, stoppingToken);

            await UpdateRunStatusAsync(runId, "running", epoch, bestLoss, stoppingToken);
        }

        var finalStatus = stoppingToken.IsCancellationRequested ? "stopped" : "completed";
        await UpdateRunStatusAsync(runId, finalStatus, _config.Epochs, bestLoss, stoppingToken);
        _logger.LogInformation("Training {Status}", finalStatus);
    }

    /// <summary>Cosine annealing with linear warmup.</summary>
    private double GetLearningRate(int epoch)
    {
        if (epoch <= _config.WarmupEpochs)
            return _config.LearningRate * epoch / _config.WarmupEpochs;

        double progress = (double)(epoch - _config.WarmupEpochs) / (_config.Epochs - _config.WarmupEpochs);
        return _config.LearningRate * 0.5 * (1 + Math.Cos(Math.PI * progress));
    }

    /// <summary>
    /// Converts a batch of DB samples into padded tensors.
    /// Handles per-sample mel_bins by reshaping each sample's MelData accordingly.
    /// </summary>
    private (Tensor mel, Tensor melLengths, Tensor targets, Tensor targetLengths)
        PrepareBatch(List<Sample> samples, Device device)
    {
        int maxFrames = samples.Max(s => s.Frames);
        int melBins = _config.NMels;
        int batchSize = samples.Count;

        // Padded mel: (B, melBins, maxFrames)
        var melData = zeros(batchSize, melBins, maxFrames);
        var melLens = new long[batchSize];

        var allTargets = new List<int>();
        var targetLens = new long[batchSize];

        for (int i = 0; i < batchSize; i++)
        {
            var s = samples[i];
            var sampleBins = (int)s.MelBins;
            var sampleFrames = (int)s.Frames;

            // MelData is float32 packed as bytes: 4 bytes per float
            var floatCount = s.MelData.Length / 4;
            var floats = new float[floatCount];
            Buffer.BlockCopy(s.MelData, 0, floats, 0, s.MelData.Length);

            // Reshape to (sampleBins, sampleFrames) and copy into padded tensor
            // Handle case where sample mel_bins differs from config
            var copyBins = Math.Min(sampleBins, melBins);
            var copyFrames = Math.Min(sampleFrames, maxFrames);
            for (int b = 0; b < copyBins; b++)
                for (int f = 0; f < copyFrames; f++)
                {
                    var srcIdx = b * sampleFrames + f;
                    if (srcIdx < floatCount)
                        melData[i, b, f] = floats[srcIdx];
                }

            melLens[i] = sampleFrames;

            // Token IDs from DB
            var tokens = s.TokenIds;
            allTargets.AddRange(tokens);
            targetLens[i] = tokens.Count;
        }

        // Per-utterance normalization (zero mean, unit variance) — matches Python pipeline
        for (int i = 0; i < batchSize; i++)
        {
            var utt = melData[i];
            var mean = utt.mean();
            var std = utt.std() + 1e-6f;
            melData[i] = (utt - mean) / std;
        }

        var melTensor = melData.to(device);
        var melLengths = tensor(melLens, dtype: ScalarType.Int64).to(device);
        var targetTensor = tensor(allTargets.ToArray(), dtype: ScalarType.Int32).to(device);
        var targetLengths = tensor(targetLens, dtype: ScalarType.Int64).to(device);

        return (melTensor, melLengths, targetTensor, targetLengths);
    }

    private async Task<int> CountTrainableSamplesAsync(CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
        return await db.Samples.CountAsync(s => s.Trainable, ct);
    }

    /// <summary>Streams shuffled batches from the database.</summary>
    private async IAsyncEnumerable<List<Sample>> LoadBatchesAsync(
        int batchSize, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        // Load all trainable sample IDs, shuffle, then fetch in batches
        var ids = await db.Samples
            .Where(s => s.Trainable)
            .Select(s => s.Id)
            .ToListAsync(ct);

        // Fisher-Yates shuffle
        var rng = new Random();
        for (int i = ids.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (ids[i], ids[j]) = (ids[j], ids[i]);
        }

        for (int offset = 0; offset < ids.Count; offset += batchSize)
        {
            if (ct.IsCancellationRequested) yield break;

            var batchIds = ids.Skip(offset).Take(batchSize).ToList();
            var samples = await db.Samples
                .Where(s => batchIds.Contains(s.Id))
                .ToListAsync(ct);

            if (samples.Count > 0)
                yield return samples;
        }
    }

    private async Task SaveCheckpointAsync(
        GrassmannTranscriptionModel model, optim.Optimizer optimizer,
        int runId, int epoch, double loss, double lr,
        int batches, int samples, bool isBest, CancellationToken ct)
    {
        var modelData = SaveModelToBytes(model);
        var optimizerData = SaveOptimizerToBytes(optimizer);
        byte[]? onnxData = null;

        _logger.LogInformation("Checkpoint epoch {Epoch}: model={ModelKB}KB optimizer={OptKB}KB",
            epoch, modelData.Length / 1024, optimizerData.Length / 1024);

        if (isBest)
        {
            // TorchSharp state dict as stand-in for ONNX
            onnxData = modelData;
        }

        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        if (isBest)
        {
            await db.Checkpoints
                .Where(c => c.TrainingRunId == runId && c.IsBest)
                .ExecuteUpdateAsync(s => s.SetProperty(c => c.IsBest, false), ct);
        }

        db.Checkpoints.Add(new Checkpoint
        {
            TrainingRunId = runId,
            Epoch = epoch,
            TrainLoss = loss,
            LearningRate = lr,
            BatchesTrained = batches,
            SamplesTrained = samples,
            ModelData = modelData,
            OptimizerData = optimizerData,
            OnnxData = onnxData,
            IsBest = isBest,
        });
        await db.SaveChangesAsync(ct);
    }

    private static byte[] SaveModelToBytes(nn.Module model)
    {
        using var ms = new MemoryStream();
        model.save(ms);
        return ms.ToArray();
    }

    private static byte[] SaveOptimizerToBytes(optim.Optimizer optimizer)
    {
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);
        ((TorchSharp.Modules.OptimizerHelper)optimizer).save_state_dict(writer);
        writer.Flush();
        return ms.ToArray();
    }

    private async Task<(int runId, int epoch, double bestLoss)?> TryResumeAsync(
        GrassmannTranscriptionModel model, optim.Optimizer optimizer,
        Device device, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        var latest = await db.Checkpoints
            .Include(c => c.TrainingRun)
            .Where(c => c.TrainingRun.Status == "running" || c.TrainingRun.Status == "stopped")
            .OrderByDescending(c => c.CreatedAt)
            .FirstOrDefaultAsync(ct);

        if (latest?.ModelData is null || latest.OptimizerData is null)
            return null;

        try
        {
            using (var ms = new MemoryStream(latest.ModelData))
                model.load(ms);
            model.to(device);

            using (var ms = new MemoryStream(latest.OptimizerData))
            using (var reader = new BinaryReader(ms))
                ((TorchSharp.Modules.OptimizerHelper)optimizer).load_state_dict(reader);

            var bestLoss = latest.TrainingRun.BestLoss ?? latest.TrainLoss;
            return (latest.TrainingRunId, latest.Epoch, bestLoss);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to load checkpoint from DB, starting fresh");
            return null;
        }
    }

    private async Task<int> CreateTrainingRunAsync(CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        var run = new TrainingRun
        {
            RunName = $"ablation-conformer-{DateTime.UtcNow:yyyyMMdd-HHmmss}",
            Status = "running",
            Config = JsonSerializer.Serialize(_config),
        };
        db.TrainingRuns.Add(run);
        await db.SaveChangesAsync(ct);
        return run.Id;
    }

    private async Task UpdateRunProgressAsync(int runId, int epoch, int batch, int totalBatches, double loss, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        await db.TrainingRuns
            .Where(r => r.Id == runId)
            .ExecuteUpdateAsync(s => s
                .SetProperty(r => r.CurrentEpoch, epoch)
                .SetProperty(r => r.CurrentBatch, batch)
                .SetProperty(r => r.TotalBatches, totalBatches)
                .SetProperty(r => r.CurrentLoss, loss),
            ct);
    }

    private async Task UpdateRunStatusAsync(int runId, string status, int epoch, double bestLoss, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        double? dbBestLoss = bestLoss < 1e38 ? bestLoss : null;

        await db.TrainingRuns
            .Where(r => r.Id == runId)
            .ExecuteUpdateAsync(s => s
                .SetProperty(r => r.Status, status)
                .SetProperty(r => r.CurrentEpoch, epoch)
                .SetProperty(r => r.BestLoss, dbBestLoss)
                .SetProperty(r => r.CompletedAt, status == "completed" ? DateTime.UtcNow : (DateTime?)null),
            ct);
    }
}
