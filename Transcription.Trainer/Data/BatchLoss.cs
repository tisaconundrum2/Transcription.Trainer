namespace Transcription.Trainer.Data;

public class BatchLoss
{
    public long Id { get; set; }
    public Guid TrainingRunId { get; set; }
    public int Epoch { get; set; }
    public int Batch { get; set; }
    public double Loss { get; set; }
    public double LearningRate { get; set; }
    public DateTime Timestamp { get; set; }
    public TrainingRun TrainingRun { get; set; } = null!;
}
