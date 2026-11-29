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

    // Latest metrics snapshot, read by the metrics API
    internal static SystemMetrics? LatestMetrics;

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

        // Pre-shuffle all IDs once; rotate window each epoch so every sample is seen
        var allIds = await LoadShuffledIdsAsync(stoppingToken);
        int poolWindowOffset = 0;

        // Load first pool synchronously (unavoidable cold start)
        var (pool, nextWindowOffset) = await LoadSamplePoolAsync(allIds, poolWindowOffset, stoppingToken);
        poolWindowOffset = nextWindowOffset;
        Task<(List<Sample> pool, int nextOffset)>? prefetchTask = null;
        int prefetchTriggerBatch = (int)(pool.Count / _config.BatchSize * 0.9);

        for (int epoch = startEpoch; epoch <= _config.Epochs && !stoppingToken.IsCancellationRequested; epoch++)
        {
            model.train();
            double epochLoss = 0;
            int batchCount = 0;

            var lr = GetLearningRate(epoch);
            foreach (var pg in optimizer.ParamGroups)
                pg.LearningRate = lr;

            int poolOffset = 0;

            while (poolOffset < pool.Count && !stoppingToken.IsCancellationRequested)
            {
                // At 90% through pool, start prefetching next window in background
                if (prefetchTask is null && batchCount >= prefetchTriggerBatch)
                {
                    var capturedOffset = poolWindowOffset;
                    prefetchTask = Task.Run(() => LoadSamplePoolAsync(allIds, capturedOffset, stoppingToken));
                    _logger.LogInformation("Prefetch started at batch {Batch}/{Trigger}", batchCount, prefetchTriggerBatch);
                }
                var currentBatch = pool.GetRange(poolOffset, Math.Min(_config.BatchSize, pool.Count - poolOffset));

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
                        poolOffset += _config.BatchSize;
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
                    poolOffset += _config.BatchSize;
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

                    if (batchCount % 50 == 0)
                    {
                        var runningAvg = epochLoss / batchCount;
                        LatestMetrics = CollectMetrics();
                        await UpdateRunProgressAsync(runId, epoch, batchCount, stepsPerEpoch, runningAvg, stoppingToken);
                    }
                }

                poolOffset += _config.BatchSize;
            }

            var avgLoss = batchCount > 0 ? epochLoss / batchCount : 0;
            _logger.LogInformation("Epoch {Epoch}/{Total} complete — avg loss={Loss:F4} lr={Lr:E2}",
                epoch, _config.Epochs, avgLoss, lr);

            bool isBest = avgLoss < bestLoss;
            if (isBest) bestLoss = avgLoss;

            await SaveCheckpointAsync(model, optimizer, runId, epoch, avgLoss, lr,
                batchCount, batchCount * _config.BatchSize, isBest, stoppingToken);

            await UpdateRunStatusAsync(runId, "running", epoch, bestLoss, stoppingToken);

            // Swap to prefetched pool for next epoch
            pool.Clear();
            if (prefetchTask is not null)
            {
                var (nextPool, nextOffset) = await prefetchTask;
                pool = nextPool;
                poolWindowOffset = nextOffset;
                prefetchTask = null;
            }
            else
            {
                // Prefetch didn't trigger (pool too small) — load synchronously
                var (nextPool, nextOffset) = await LoadSamplePoolAsync(allIds, poolWindowOffset, stoppingToken);
                pool = nextPool;
                poolWindowOffset = nextOffset;
            }

            if (poolWindowOffset >= allIds.Count)
            {
                ShuffleInPlace(allIds);
                poolWindowOffset = 0;
            }
            prefetchTriggerBatch = (int)(pool.Count / _config.BatchSize * 0.9);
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

    /// <summary>Load a sliding window of samples that fits in 85% of available RAM.</summary>
    private async Task<(List<Sample> pool, int nextOffset)> LoadSamplePoolAsync(
        List<string> allIds, int windowOffset, CancellationToken ct)
    {
        var gcInfo = GC.GetGCMemoryInfo();
        long totalRam = gcInfo.TotalAvailableMemoryBytes;
        long usedRam = Process.GetCurrentProcess().WorkingSet64;
        long availableRam = totalRam - usedRam;
        long budget = (long)(availableRam * 0.85);

        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        var probe = await db.Samples
            .Where(s => s.Trainable)
            .Take(100)
            .Select(s => (int)s.MelData.Length)
            .ToListAsync(ct);

        long avgSampleBytes = probe.Count > 0 ? (long)probe.Average() + 250 : 100_000;
        int maxSamples = (int)Math.Min(allIds.Count, budget / avgSampleBytes);
        maxSamples = Math.Max(maxSamples, _config.BatchSize);

        // Take a window starting at windowOffset, wrapping around if needed
        var selectedIds = new List<string>(maxSamples);
        for (int i = 0; i < maxSamples; i++)
            selectedIds.Add(allIds[(windowOffset + i) % allIds.Count]);

        int nextOffset = windowOffset + maxSamples;

        _logger.LogInformation(
            "RAM budget: {BudgetMB}MB, avg sample ~{AvgKB}KB -> loading {Count}/{Total} samples (window {Start}-{End})",
            budget / (1024 * 1024), avgSampleBytes / 1024, maxSamples, allIds.Count,
            windowOffset, (windowOffset + maxSamples - 1) % allIds.Count);

        var pool = new List<Sample>(maxSamples);
        const int chunkSize = 5000;
        for (int i = 0; i < selectedIds.Count; i += chunkSize)
        {
            if (ct.IsCancellationRequested) break;
            var chunk = selectedIds.Skip(i).Take(chunkSize).ToList();
            var samples = await db.Samples
                .Where(s => chunk.Contains(s.Id))
                .AsNoTracking()
                .ToListAsync(ct);
            pool.AddRange(samples);
        }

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
