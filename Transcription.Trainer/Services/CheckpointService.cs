using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;
using TorchSharp;
using static TorchSharp.torch;

namespace Transcription.Trainer.Services;

public class CheckpointService
{
    private readonly IServiceScopeFactory _scopeFactory;
    private readonly ILogger<CheckpointService> _logger;

    public CheckpointService(IServiceScopeFactory scopeFactory, ILogger<CheckpointService> logger)
    {
        _scopeFactory = scopeFactory;
        _logger = logger;
    }

    public async Task SaveAsync(
        GrassmannTranscriptionModel model, optim.Optimizer optimizer,
        int runId, int epoch, double loss, double lr,
        int batches, int samples, bool isBest, CancellationToken ct)
    {
        var modelData = SaveModelToBytes(model);
        var optimizerData = SaveOptimizerToBytes(optimizer);

        _logger.LogInformation("Checkpoint epoch {Epoch}: model={ModelKB}KB optimizer={OptKB}KB",
            epoch, modelData.Length / 1024, optimizerData.Length / 1024);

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
            OnnxData = isBest ? modelData : null,
            IsBest = isBest,
        });

        try
        {
            db.Database.SetCommandTimeout(1200);
            await db.SaveChangesAsync(ct);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to save checkpoint epoch {Epoch} — training continues", epoch);
        }
    }

    public async Task<(int runId, int epoch, double bestLoss)?> TryResumeAsync(
        GrassmannTranscriptionModel model, optim.Optimizer optimizer,
        Device device, CancellationToken ct, int? specificRunId = null, int? checkpointId = null)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
        db.Database.SetCommandTimeout(1200);

        Console.WriteLine($"[{DateTime.UtcNow:HH:mm:ss}] Loading checkpoint{(checkpointId.HasValue ? $" {checkpointId}" : " (latest)")}...");

        Checkpoint? latest;
        if (checkpointId.HasValue)
        {
            latest = await db.Checkpoints.Include(c => c.TrainingRun)
                .FirstOrDefaultAsync(c => c.Id == checkpointId.Value, ct);
        }
        else
        {
            var query = db.Checkpoints.Include(c => c.TrainingRun).AsQueryable();
            query = specificRunId.HasValue
                ? query.Where(c => c.TrainingRunId == specificRunId.Value)
                : query.Where(c => c.TrainingRun.Status == "running" || c.TrainingRun.Status == "stopped");
            latest = await query.OrderByDescending(c => c.CreatedAt).FirstOrDefaultAsync(ct);
        }

        Console.WriteLine($"[{DateTime.UtcNow:HH:mm:ss}] Checkpoint query complete: " +
            (latest is not null ? $"id={latest.Id} epoch={latest.Epoch} model={latest.ModelData?.Length / 1024}KB" : "none"));

        if (latest?.ModelData is null)
            return null;

        try
        {
            using (var ms = new MemoryStream(latest.ModelData))
                model.load(ms);
            model.to(device);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to load model from checkpoint, starting fresh");
            return null;
        }

        if (latest.OptimizerData is not null)
        {
            try
            {
                using var ms = new MemoryStream(latest.OptimizerData);
                using var reader = new BinaryReader(ms);
                ((TorchSharp.Modules.OptimizerHelper)optimizer).load_state_dict(reader);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to load optimizer state, using fresh optimizer");
            }
        }

        var bestLoss = latest.TrainingRun.BestLoss ?? latest.TrainLoss;
        return (latest.TrainingRunId, latest.Epoch, bestLoss);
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
}
