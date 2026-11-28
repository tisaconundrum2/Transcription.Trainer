namespace Transcription.Trainer.Data;

public partial class Checkpoint
{
    public int Id { get; set; }
    public int TrainingRunId { get; set; }
    public int Epoch { get; set; }
    public double TrainLoss { get; set; }
    public double LearningRate { get; set; }
    public int BatchesTrained { get; set; }
    public int SamplesTrained { get; set; }

    // File paths for resume
    public string ModelPath { get; set; } = null!;
    public string OptimizerPath { get; set; } = null!;
    public string? OnnxPath { get; set; }

    public bool IsBest { get; set; }
    public DateTime CreatedAt { get; set; }

    public TrainingRun TrainingRun { get; set; } = null!;
}
