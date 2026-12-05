namespace Transcription.Trainer.Models;

public class GrassmannConfig
{
    // Audio features
    public int NMels { get; set; } = 80;
    public int SampleRate { get; set; } = 16000;
    public int NFft { get; set; } = 400;
    public int HopLength { get; set; } = 160;

    // Model architecture
    public int DModel { get; set; } = 256;
    public int RReduced { get; set; } = 32;
    public int NLayers { get; set; } = 6;
    public int DFf { get; set; } = 1024;
    public float Dropout { get; set; } = 0.1f;

    // Grassmann-specific
    public int[] WindowOffsets { get; set; } = [1, 2, 4, 8, 12, 16];
    public float Eps { get; set; } = 1e-8f;
    public bool TwoSided { get; set; } = true; // encoder/CTC mode

    // Conformer
    public int ConvKernelSize { get; set; } = 31;
    public int ConvChannels { get; set; } = 256;

    // Training
    public float LearningRate { get; set; } = 3e-4f;
    public float WeightDecay { get; set; } = 1e-2f;
    public int BatchSize { get; set; } = 32;
    public int Epochs { get; set; } = 50;
    public int WarmupEpochs { get; set; } = 3;
    public int MaxSeqLen { get; set; } = 2048;

    // Resume from a specific checkpoint ID (set via env var or API)
    public int? ResumeCheckpointId { get; set; }
    public int StartEpoch { get; set; } = 1;
    public string? CorrelationId { get; set; }
    public bool FreshStart { get; set; }

    // Data filtering — comma-separated list of dataset names (empty = all)
    public string? Dataset { get; set; }
    public List<string> DatasetList => string.IsNullOrEmpty(Dataset)
        ? [] : Dataset.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();

    // Vocab: 26 letters + space + apostrophe + blank
    public int VocabSize { get; set; } = 29;

    public int PluckerDim => RReduced * (RReduced - 1) / 2;
}
