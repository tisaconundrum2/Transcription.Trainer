using System.Diagnostics;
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
    private readonly Logging.TrainingDbLoggerProvider? _dbLogProvider;

    // Latest metrics snapshot, read by the metrics API
    internal static SystemMetrics? LatestMetrics;

    public Worker(IServiceScopeFactory scopeFactory, ILogger<Worker> logger, IConfiguration configuration,
        Logging.TrainingDbLoggerProvider? dbLogProvider = null)
    {
        _scopeFactory = scopeFactory;
        _logger = logger;
        _config = new GrassmannConfig();
        configuration.GetSection("Training").Bind(_config);
        _dbLogProvider = dbLogProvider;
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

        if (_dbLogProvider is not null)
            _dbLogProvider.RunId = runId;

        await UpdateRunStatusAsync(runId, "running", startEpoch, bestLoss, stoppingToken);

        var totalSamples = await CountTrainableSamplesAsync(stoppingToken);
        _logger.LogInformation("Trainable samples: {Count}", totalSamples);
        int stepsPerEpoch = (int)Math.Ceiling((double)totalSamples / _config.BatchSize);

        var allIds = await LoadShuffledIdsAsync(stoppingToken);
        int poolWindowOffset = 0;

        // Measure RAM after model+CUDA are loaded so budget reflects actual availability
        int poolSize = ComputePoolSize(totalSamples);
        int coldStartSize = Math.Max(poolSize / 10, _config.BatchSize);
        _logger.LogInformation("Pool capacity: {PoolSize}, cold start: {ColdStart}", poolSize, coldStartSize);

        // Fixed-capacity pool — backfill can only replace slots, never grow
        var pool = new Sample[poolSize];
        var (initialSamples, nextWindowOffset) = await LoadSamplePoolAsync(allIds, poolWindowOffset, coldStartSize, stoppingToken);
        poolWindowOffset = nextWindowOffset;
        for (int i = 0; i < initialSamples.Count; i++)
            pool[i] = initialSamples[i];
        initialSamples = null; // free the temp list

        // Ring buffer state: reader (poolOffset) chases writer (backfillHead)
        int poolOffset = 0;
        int poolReady = coldStartSize; // how many slots have real data
        int backfillHead = coldStartSize; // first empty slot to fill
        Task? backfillTask = null;
        int backfillWritten = 0;

        int backfillChunkSize = poolSize / 4;

        // Immediately start filling the remaining 90% of the pool
        {
            var capturedHead = backfillHead;
            var capturedOffset = poolWindowOffset;
            var capturedChunk = Math.Min(backfillChunkSize, poolSize - coldStartSize);
            var capturedReader = 0; // reader starts at 0
            backfillTask = Task.Run(async () =>
            {
                backfillWritten = await BackfillPoolAsync(pool, capturedHead, capturedChunk, capturedReader, allIds, capturedOffset, stoppingToken);
            });
            _logger.LogInformation("Initial backfill started: filling slots {Start}-{End}", capturedHead, capturedHead + capturedChunk - 1);
        }

        int epoch = startEpoch;
        double epochLoss = 0;
        int batchCount = 0;
        int validBatchCount = 0;
        int globalBatch = 0;

        model.train();
        var lr = GetLearningRate(epoch);
        foreach (var pg in optimizer.ParamGroups)
            pg.LearningRate = lr;

        while (epoch <= _config.Epochs && !stoppingToken.IsCancellationRequested)
        {
            int consumed = (poolOffset - backfillHead + pool.Length) % pool.Length;
            if (backfillTask is null && consumed >= backfillChunkSize)
            {
                var capturedHead = backfillHead;
                var capturedOffset = poolWindowOffset;
                var capturedChunk = Math.Min(backfillChunkSize, consumed);
                var capturedReader = poolOffset;
                backfillTask = Task.Run(async () =>
                {
                    backfillWritten = await BackfillPoolAsync(pool, capturedHead, capturedChunk, capturedReader, allIds, capturedOffset, stoppingToken);
                });
            }

            // Collect completed backfill
            if (backfillTask is not null && backfillTask.IsCompleted)
            {
                await backfillTask;
                poolReady = Math.Min(poolReady + backfillWritten, pool.Length);
                backfillHead = (backfillHead + backfillWritten) % pool.Length;
                poolWindowOffset += backfillWritten;
                if (poolWindowOffset >= allIds.Count)
                {
                    ShuffleInPlace(allIds);
                    poolWindowOffset = 0;
                }
                backfillTask = null;
            }

            // Wait if reader is about to overtake available data
            if (poolOffset >= poolReady && poolReady < pool.Length)
            {
                if (backfillTask is not null)
                {
                    _logger.LogInformation("Waiting for backfill at offset {Offset}/{Ready}", poolOffset, poolReady);
                    await backfillTask;
                    poolReady = Math.Min(poolReady + backfillWritten, pool.Length);
                    backfillHead = (backfillHead + backfillWritten) % pool.Length;
                    poolWindowOffset += backfillWritten;
                    if (poolWindowOffset >= allIds.Count)
                    {
                        ShuffleInPlace(allIds);
                        poolWindowOffset = 0;
                    }
                    backfillTask = null;
                }
            }

            int available = poolReady >= pool.Length
                ? pool.Length
                : poolReady - poolOffset;
            var batchSize = Math.Min(_config.BatchSize, available);
            if (batchSize <= 0) { await Task.Delay(100, stoppingToken); continue; }
            // Clamp to array end — don't wrap mid-batch
            batchSize = Math.Min(batchSize, pool.Length - poolOffset);
            var currentBatch = new ArraySegment<Sample>(pool, poolOffset, batchSize).ToList();
            poolOffset = (poolOffset + batchSize) % pool.Length;

            using var scope = NewDisposeScope();
            var (melTensor, melLengths, targetTensor, targetLengths) = PrepareBatch(currentBatch, device);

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

            // Filter samples where CTC constraint is violated
            var tgtLens32 = targetLengths.to(ScalarType.Int32);
            var validMask = outputLengths.ge(tgtLens32);
            if (!validMask.all().item<bool>())
            {
                var validCount = (int)validMask.sum().item<long>();
                if (validCount == 0)
                {
                    batchCount++;
                    globalBatch++;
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
                goto EndOfBatch;
            }

            optimizer.zero_grad();
            loss.backward();
            nn.utils.clip_grad_norm_(model.parameters(), 5.0);
            optimizer.step();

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
                    LatestMetrics = CollectMetrics();
                    await UpdateRunProgressAsync(runId, epoch, batchCount, stepsPerEpoch, runningAvg, stoppingToken);
                    await SaveBatchLossAsync(runId, epoch, batchCount, lossVal, lr, stoppingToken);
                }
            }

            EndOfBatch:

            // Epoch boundary: every stepsPerEpoch batches
            if (batchCount >= stepsPerEpoch)
            {
                var avgLoss = validBatchCount > 0 ? epochLoss / validBatchCount : double.NaN;
                _logger.LogInformation("Epoch {Epoch}/{Total} complete — avg loss={Loss:F4} lr={Lr:E2} ({Valid}/{Batches} valid)",
                    epoch, _config.Epochs, avgLoss, lr, validBatchCount, batchCount);

                bool isBest = !double.IsNaN(avgLoss) && avgLoss < bestLoss;
                if (isBest) bestLoss = avgLoss;

                await SaveCheckpointAsync(model, optimizer, runId, epoch, avgLoss, lr,
                    batchCount, batchCount * _config.BatchSize, isBest, stoppingToken);
                await UpdateRunStatusAsync(runId, "running", epoch, bestLoss, stoppingToken);

                epoch++;
                epochLoss = 0;
                batchCount = 0;
                validBatchCount = 0;

                lr = GetLearningRate(epoch);
                foreach (var pg in optimizer.ParamGroups)
                    pg.LearningRate = lr;
            }

            continue; // keep the ring spinning
        }

        var finalStatus = stoppingToken.IsCancellationRequested ? "stopped" : "completed";
        await UpdateRunStatusAsync(runId, finalStatus, _config.Epochs, bestLoss, stoppingToken);
        _logger.LogInformation("Training {Status}", finalStatus);
    }

    private async Task SaveBatchLossAsync(int runId, int epoch, int batch, double loss, double lr, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
        db.BatchLosses.Add(new BatchLoss
        {
            TrainingRunId = runId,
            Epoch = epoch,
            Batch = batch,
            Loss = loss,
            LearningRate = lr,
            Timestamp = DateTime.UtcNow,
        });
        await db.SaveChangesAsync(ct);
    }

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

        // Build padded mel as flat C# array — avoids per-element TorchSharp interop
        var flatMel = new float[batchSize * melBins * maxFrames];
        var melLens = new long[batchSize];
        var allTargets = new List<int>();
        var targetLens = new long[batchSize];

        for (int i = 0; i < batchSize; i++)
        {
            var s = samples[i];
            var sampleBins = (int)s.MelBins;
            var sampleFrames = (int)s.Frames;

            var floatCount = s.MelData.Length / 4;
            var floats = new float[floatCount];
            Buffer.BlockCopy(s.MelData, 0, floats, 0, s.MelData.Length);

            var copyBins = Math.Min(sampleBins, melBins);
            var copyFrames = Math.Min(sampleFrames, maxFrames);
            var batchOffset = i * melBins * maxFrames;
            for (int b = 0; b < copyBins; b++)
            {
                var srcRow = b * sampleFrames;
                var dstRow = batchOffset + b * maxFrames;
                var count = Math.Min(copyFrames, floatCount - srcRow);
                if (count > 0)
                    Array.Copy(floats, srcRow, flatMel, dstRow, count);
            }

            melLens[i] = sampleFrames;
            allTargets.AddRange(s.TokenIds);
            targetLens[i] = s.TokenIds.Count;
        }

        // Per-utterance normalization excluding zero-padding
        for (int i = 0; i < batchSize; i++)
        {
            int frames = (int)melLens[i];
            int offset = i * melBins * maxFrames;
            double sum = 0, sumSq = 0;
            int count = melBins * frames;
            for (int b = 0; b < melBins; b++)
                for (int f = 0; f < frames; f++)
                {
                    float v = flatMel[offset + b * maxFrames + f];
                    sum += v;
                    sumSq += v * v;
                }
            float mean = (float)(sum / count);
            float std = (float)Math.Sqrt(sumSq / count - mean * mean) + 1e-6f;
            for (int b = 0; b < melBins; b++)
                for (int f = 0; f < frames; f++)
                {
                    int idx = offset + b * maxFrames + f;
                    flatMel[idx] = (flatMel[idx] - mean) / std;
                }
        }

        var melData = tensor(flatMel, [batchSize, melBins, maxFrames]);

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

    private async Task<List<string>> LoadShuffledIdsAsync(CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        var ids = await db.Samples
            .Where(s => s.Trainable)
            .Select(s => s.Id)
            .ToListAsync(ct);

        ShuffleInPlace(ids);
        return ids;
    }

    private static void ShuffleInPlace<T>(List<T> list)
    {
        var rng = new Random();
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }

    private int ComputePoolSize(int totalSamples)
    {
        var gcInfo = GC.GetGCMemoryInfo();
        long totalRam = gcInfo.TotalAvailableMemoryBytes;
        long usedRam = Process.GetCurrentProcess().WorkingSet64;
        long availableRam = totalRam - usedRam;
        long budget = (long)(availableRam * 0.60);
        // ~100KB avg sample + EF/Npgsql buffer overhead during backfill
        long avgSampleBytes = 100_000 + 250;
        int maxSamples = (int)Math.Min(totalSamples, budget / avgSampleBytes);
        return Math.Max(maxSamples, _config.BatchSize);
    }

    /// <summary>Replace consumed ring buffer slots starting at writeHead.</summary>
    private async Task<int> BackfillPoolAsync(
        Sample[] pool, int writeHead, int count, int readerPos, List<string> allIds, int windowOffset, CancellationToken ct)
    {
        // Guard: never write into the zone the reader is about to consume
        int gap = (readerPos - writeHead + pool.Length) % pool.Length;
        if (gap == 0) gap = pool.Length; // fully consumed = safe to write all
        int safeCount = Math.Min(count, gap - _config.BatchSize);
        if (safeCount <= 0)
        {
            _logger.LogWarning("Backfill skipped: writer at {Write} too close to reader at {Read}", writeHead, readerPos);
            return 0;
        }

        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        int toLoad = Math.Min(safeCount, allIds.Count);
        int skipPos = windowOffset % allIds.Count;

        var samples = await db.Samples
            .Where(s => s.Trainable)
            .OrderBy(s => s.Id)
            .Skip(skipPos)
            .Take(toLoad)
            .AsNoTracking()
            .ToListAsync(ct);

        for (int i = 0; i < samples.Count; i++)
            pool[(writeHead + i) % pool.Length] = samples[i];

        _logger.LogInformation("Backfill: wrote {Count} samples at ring pos {Head} (reader at {Reader})",
            samples.Count, writeHead, readerPos);
        return samples.Count;
    }

    private async Task<(List<Sample> pool, int nextOffset)> LoadSamplePoolAsync(
        List<string> allIds, int windowOffset, int maxSamples, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        int nextOffset = windowOffset + maxSamples;

        _logger.LogInformation(
            "Loading {Count}/{Total} samples (window {Start}-{End})",
            maxSamples, allIds.Count, windowOffset, (windowOffset + maxSamples - 1) % allIds.Count);

        var pool = await db.Samples
            .Where(s => s.Trainable)
            .OrderBy(s => s.Id)
            .Skip(windowOffset % allIds.Count)
            .Take(maxSamples)
            .AsNoTracking()
            .ToListAsync(ct);

        ShuffleInPlace(pool);

        _logger.LogInformation("Loaded {Count} samples into RAM ({MB}MB)",
            pool.Count, GC.GetTotalMemory(false) / (1024 * 1024));

        return (pool, nextOffset);
    }

    private static SystemMetrics CollectMetrics()
    {
        var proc = Process.GetCurrentProcess();
        var gcInfo = GC.GetGCMemoryInfo();

        var metrics = new SystemMetrics
        {
            RamUsedMb = proc.WorkingSet64 / (1024.0 * 1024.0),
            RamTotalMb = gcInfo.TotalAvailableMemoryBytes / (1024.0 * 1024.0),
            CpuPercent = GetCpuPercent(proc),
        };

        if (cuda.is_available())
        {
            try
            {
                var psi = new ProcessStartInfo("nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits")
                {
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                using var p = Process.Start(psi);
                if (p is not null)
                {
                    var output = p.StandardOutput.ReadToEnd().Trim();
                    p.WaitForExit(2000);
                    var parts = output.Split(',', StringSplitOptions.TrimEntries);
                    if (parts.Length >= 4)
                    {
                        metrics.GpuName = parts[0];
                        if (double.TryParse(parts[1], out var memUsed))
                            metrics.GpuMemUsedMb = memUsed;
                        if (double.TryParse(parts[2], out var memTotal))
                            metrics.GpuMemTotalMb = memTotal;
                        if (double.TryParse(parts[3], out var util))
                            metrics.GpuUtilPercent = util;
                    }
                }
            }
            catch { }
        }

        return metrics;
    }

    private static double? _lastCpuTime;
    private static DateTime _lastCpuCheck = DateTime.MinValue;

    private static double GetCpuPercent(Process proc)
    {
        var now = DateTime.UtcNow;
        var cpuTime = proc.TotalProcessorTime.TotalMilliseconds;
        if (_lastCpuTime is null || (now - _lastCpuCheck).TotalSeconds < 0.5)
        {
            _lastCpuTime = cpuTime;
            _lastCpuCheck = now;
            return 0;
        }
        var elapsed = (now - _lastCpuCheck).TotalMilliseconds;
        var cpuDelta = cpuTime - _lastCpuTime.Value;
        _lastCpuTime = cpuTime;
        _lastCpuCheck = now;
        return Math.Min(100, cpuDelta / elapsed / Environment.ProcessorCount * 100);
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

        string? metricsJson = LatestMetrics is not null ? JsonSerializer.Serialize(LatestMetrics) : null;

        await db.TrainingRuns
            .Where(r => r.Id == runId)
            .ExecuteUpdateAsync(s => s
                .SetProperty(r => r.CurrentEpoch, epoch)
                .SetProperty(r => r.CurrentBatch, batch)
                .SetProperty(r => r.TotalBatches, totalBatches)
                .SetProperty(r => r.CurrentLoss, loss)
                .SetProperty(r => r.MetricsJson, metricsJson),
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
