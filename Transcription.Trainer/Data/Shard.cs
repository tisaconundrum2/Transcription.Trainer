using System;
using System.Collections.Generic;

namespace Transcription.Trainer.Data;

public partial class Shard
{
    public string Name { get; set; } = null!;

    public int SampleCount { get; set; }

    public long TotalFrames { get; set; }

    public long SizeBytes { get; set; }

    public DateTime? ImportedAt { get; set; }
}
