using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Services;

public class TrainingRunService
{
    private readonly IServiceScopeFactory _scopeFactory;

    public TrainingRunService(IServiceScopeFactory scopeFactory)
    {
        _scopeFactory = scopeFactory;
    }

    public async Task<Guid> CreateRunAsync(GrassmannConfig config, CancellationToken ct, Guid? id = null)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        var run = new TrainingRun
        {
            Id = id ?? Guid.NewGuid(),
            RunName = $"ablation-conformer-{DateTime.UtcNow:yyyyMMdd-HHmmss}",
            Status = "running",
            Config = JsonSerializer.Serialize(config),
        };
        db.TrainingRuns.Add(run);
        await db.SaveChangesAsync(ct);
        return run.Id;
    }

    public async Task UpdateStatusAsync(Guid runId, string status, int epoch, double bestLoss, CancellationToken ct,
        double? bestValLoss = null)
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
                .SetProperty(r => r.BestValLoss, bestValLoss)
                .SetProperty(r => r.CompletedAt, status == "completed" ? DateTime.UtcNow : (DateTime?)null),
            ct);
    }

    public async Task UpdateProgressAsync(Guid runId, int epoch, int batch, int totalBatches, double loss, SystemMetrics? metrics, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        string? metricsJson = metrics is not null ? JsonSerializer.Serialize(metrics) : null;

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

    public async Task SaveBatchLossAsync(Guid runId, int epoch, int batch, double loss, double lr, CancellationToken ct)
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
}
