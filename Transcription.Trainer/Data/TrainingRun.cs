using System;
using System.Collections.Generic;

namespace Transcription.Trainer.Data;

public partial class TrainingRun
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public string RunName { get; set; } = null!;

    public DateTime? StartedAt { get; set; }

    public DateTime? CompletedAt { get; set; }

    public int? ShardCount { get; set; }

    public int? SampleCount { get; set; }

    public string? Config { get; set; }

    public int? CurrentEpoch { get; set; }

    public int? CurrentBatch { get; set; }

    public int? TotalBatches { get; set; }

    public double? CurrentLoss { get; set; }

    public string? MetricsJson { get; set; }

    public double? BestLoss { get; set; }

    public double? BestValLoss { get; set; }

    public string? Status { get; set; }

    public ICollection<Checkpoint> Checkpoints { get; set; } = new List<Checkpoint>();
}
