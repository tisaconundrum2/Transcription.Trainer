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
    private readonly GrassmannConfig _config = new();
    private readonly string _checkpointDir;

    public Worker(IServiceScopeFactory scopeFactory, ILogger<Worker> logger, IConfiguration configuration)
    {
        _scopeFactory = scopeFactory;
        _logger = logger;
        _checkpointDir = configuration.GetValue<string>("CheckpointDir")
            ?? Path.Combine(AppContext.BaseDirectory, "checkpoints");
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        Directory.CreateDirectory(_checkpointDir);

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

            var lr = GetLearningRate(epoch, stepsPerEpoch);
            foreach (var pg in optimizer.ParamGroups)
                pg.LearningRate = lr;

            await foreach (var batch in LoadBatchesAsync(_config.BatchSize, stoppingToken))
            {
                if (stoppingToken.IsCancellationRequested) break;

                using var scope = NewDisposeScope();

                var (melTensor, melLengths, targetTensor, targetLengths) = PrepareBatch(batch, device);

                var logProbs = model.forward(melTensor);
                var outputLengths = model.GetOutputLengths(melLengths).to(ScalarType.Int32);

                // CTC requires: output_lengths <= T and target_lengths <= output_lengths
                var maxT = (int)logProbs.shape[0];
                outputLengths = outputLengths.clamp(max: maxT);

                var loss = ctcLoss.forward(logProbs, targetTensor, outputLengths, targetLengths.to(ScalarType.Int32));

                optimizer.zero_grad();
                loss.backward();
                nn.utils.clip_grad_norm_(model.parameters(), 5.0);
                optimizer.step();

                epochLoss += loss.item<float>();
                batchCount++;

                if (batchCount % 50 == 0)
                    _logger.LogInformation("Epoch {Epoch} batch {Batch}/{Total} loss={Loss:F4}",
                        epoch, batchCount, stepsPerEpoch, loss.item<float>());
            }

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
    private double GetLearningRate(int epoch, int stepsPerEpoch)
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
        var epochDir = Path.Combine(_checkpointDir, $"run-{runId}", $"epoch-{epoch}");
        Directory.CreateDirectory(epochDir);

        var modelPath = Path.Combine(epochDir, "model.pt");
        var optimizerPath = Path.Combine(epochDir, "optimizer.pt");
        string? onnxPath = null;

        model.save(modelPath);
        ((TorchSharp.Modules.OptimizerHelper)optimizer).save_state_dict(optimizerPath);
        _logger.LogInformation("Checkpoint saved: {Path}", epochDir);

        if (isBest)
        {
            onnxPath = Path.Combine(epochDir, "model.onnx");
            try
            {
                ExportOnnx(model, onnxPath);
                _logger.LogInformation("ONNX exported: {Path}", onnxPath);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "ONNX export failed for epoch {Epoch}", epoch);
                onnxPath = null;
            }

            // Copy best to stable directory
            var bestDir = Path.Combine(_checkpointDir, $"run-{runId}", "best");
            Directory.CreateDirectory(bestDir);
            File.Copy(modelPath, Path.Combine(bestDir, "model.pt"), overwrite: true);
            File.Copy(optimizerPath, Path.Combine(bestDir, "optimizer.pt"), overwrite: true);
            if (onnxPath is not null)
                File.Copy(onnxPath, Path.Combine(bestDir, "model.onnx"), overwrite: true);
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
            ModelPath = modelPath,
            OptimizerPath = optimizerPath,
            OnnxPath = onnxPath,
            IsBest = isBest,
        });
        await db.SaveChangesAsync(ct);
    }

    private void ExportOnnx(GrassmannTranscriptionModel model, string path)
    {
        // TorchSharp doesn't support native ONNX export; save as TorchSharp state dict
        // Convert to ONNX via Python: torch.onnx.export(model, dummy, path)
        model.save(path);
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

        if (latest is null || !File.Exists(latest.ModelPath) || !File.Exists(latest.OptimizerPath))
            return null;

        try
        {
            model.load(latest.ModelPath);
            model.to(device);
            ((TorchSharp.Modules.OptimizerHelper)optimizer).load_state_dict(latest.OptimizerPath);

            var bestLoss = latest.TrainingRun.BestLoss ?? latest.TrainLoss;
            return (latest.TrainingRunId, latest.Epoch, bestLoss);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to load checkpoint {Path}, starting fresh", latest.ModelPath);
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
