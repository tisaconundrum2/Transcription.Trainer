using Transcription.Importer.Audio;

namespace Transcription.Importer.Datasets;

/// <summary>
/// Downloads LibriSpeech from HuggingFace (openslr/librispeech_asr).
/// Audio: 16kHz FLAC (re-encoded to WAV in parquet). Transcript: uppercase, no punctuation.
/// </summary>
public class LibriSpeechDownloader : HuggingFaceDownloaderBase
{
    private readonly string _split;

    public override string DatasetName => "librispeech";
    protected override string RepoId => "openslr/librispeech_asr";
    protected override string Config => "all";
    protected override string Split => _split;

    public LibriSpeechDownloader(HttpClient http, IMelTransform mel, ILogger<LibriSpeechDownloader> logger,
        string? hfToken = null, string split = "train.clean.100")
        : base(http, mel, logger, hfToken)
    {
        _split = split;
    }

    protected override string GetIdColumnName() => "id";
    protected override string GetTextColumnName() => "text";
}
