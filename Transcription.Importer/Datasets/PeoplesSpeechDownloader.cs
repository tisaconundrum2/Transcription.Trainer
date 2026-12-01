using Transcription.Importer.Audio;

namespace Transcription.Importer.Datasets;

/// <summary>
/// Downloads People's Speech from HuggingFace (MLCommons/peoples_speech).
/// Audio: 16kHz (re-encoded to WAV in parquet). Transcript: text column.
/// </summary>
public class PeoplesSpeechDownloader : HuggingFaceDownloaderBase
{
    public override string DatasetName => "peoples-speech";
    protected override string RepoId => "MLCommons/peoples_speech";
    protected override string Config => "clean";
    protected override string Split => "train";

    public PeoplesSpeechDownloader(HttpClient http, IMelTransform mel, ILogger<PeoplesSpeechDownloader> logger,
        string? hfToken = null)
        : base(http, mel, logger, hfToken) { }

    protected override string GetIdColumnName() => "id";
    protected override string GetTextColumnName() => "text";
}
