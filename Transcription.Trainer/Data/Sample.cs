using System;
using System.Collections.Generic;

namespace Transcription.Trainer.Data;

public partial class Sample
{
    public string Id { get; set; } = null!;

    public short MelBins { get; set; }

    public short Frames { get; set; }

    public byte[] MelData { get; set; } = null!;

    public List<int> TokenIds { get; set; } = null!;

    public string? SourceShard { get; set; }

    public DateTime? CreatedAt { get; set; }

    public string? Transcript { get; set; }

    public bool Trainable { get; set; }

    public string? Dataset { get; set; }
}
