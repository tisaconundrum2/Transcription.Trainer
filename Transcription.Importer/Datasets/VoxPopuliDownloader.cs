using Transcription.Importer.Audio;

namespace Transcription.Importer.Datasets;

/// <summary>
/// Downloads VoxPopuli from HuggingFace (facebook/voxpopuli).
/// English ASR split; ~30% of utterances dropped by 0.1–15s duration filter.
/// Audio: 16kHz OGG (re-encoded to WAV in parquet). Transcript: normalized_text.
/// </summary>
public class VoxPopuliDownloader : HuggingFaceDownloaderBase
{
    public override string DatasetName => "voxpopuli";
    protected override string RepoId => "facebook/voxpopuli";
    protected override string Config => "en";
    protected override string Split => "train";

    public VoxPopuliDownloader(HttpClient http, IMelTransform mel, ILogger<VoxPopuliDownloader> logger,
        string? hfToken = null)
        : base(http, mel, logger, hfToken) { }

    protected override string GetIdColumnName() => "audio_id";
    protected override string GetTextColumnName() => "normalized_text";
}
