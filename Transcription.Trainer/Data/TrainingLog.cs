namespace Transcription.Trainer.Data;

public class TrainingLog
{
    public long Id { get; set; }
    public Guid TrainingRunId { get; set; }
    public DateTime Timestamp { get; set; }
    public string Level { get; set; } = "Information";
    public string Message { get; set; } = "";
    public TrainingRun TrainingRun { get; set; } = null!;
}
