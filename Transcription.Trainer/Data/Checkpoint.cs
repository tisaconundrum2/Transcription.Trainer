namespace Transcription.Trainer.Data;

public partial class Checkpoint
{
    public int Id { get; set; }
    public Guid TrainingRunId { get; set; }
    public int Epoch { get; set; }
    public double TrainLoss { get; set; }
    public double? ValLoss { get; set; }
    public double LearningRate { get; set; }
    public int BatchesTrained { get; set; }
    public int SamplesTrained { get; set; }

    public byte[] ModelData { get; set; } = null!;
    public byte[] OptimizerData { get; set; } = null!;
    public byte[]? OnnxData { get; set; }

    public bool IsBest { get; set; }
    public DateTime CreatedAt { get; set; }

    public TrainingRun TrainingRun { get; set; } = null!;
}
