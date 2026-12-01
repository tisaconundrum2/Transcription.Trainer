using System.Text.Json;
using System.Text.RegularExpressions;
using Parquet;
using Parquet.Data;
using Parquet.Schema;
using Transcription.Importer.Audio;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;

namespace Transcription.Importer.Datasets;

/// <summary>
/// Base class for HuggingFace parquet-based dataset downloaders.
/// Handles shard listing via HF API, downloading parquet files,
/// and the common audio → mel → Sample pipeline.
/// </summary>
public abstract class HuggingFaceDownloaderBase : IDatasetDownloader
{
    private readonly HttpClient _http;
    private readonly IMelTransform _mel;
    private readonly ILogger _logger;

    protected const int MinAudioSamples = 1_600;   // 0.1s at 16kHz
    protected const int MaxAudioSamples = 240_000; // 15s at 16kHz

    public abstract string DatasetName { get; }
    protected abstract string RepoId { get; }
    protected abstract string Config { get; }
    protected abstract string Split { get; }

    protected HuggingFaceDownloaderBase(HttpClient http, IMelTransform mel, ILogger logger, string? hfToken)
    {
        _http = http;
        _mel = mel;
        _logger = logger;
        if (!string.IsNullOrEmpty(hfToken))
            _http.DefaultRequestHeaders.Authorization =
                new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", hfToken);
    }

    public async Task<IReadOnlyList<DatasetShard>> ListShardsAsync(CancellationToken ct)
    {
        // datasets-server API returns resolve URLs with sizes, filtered by split
        string url = $"https://datasets-server.huggingface.co/parquet?dataset={RepoId}&config={Config}&split={Split}";
        var response = await _http.GetAsync(url, ct);
        response.EnsureSuccessStatusCode();
        var json = await response.Content.ReadAsStringAsync(ct);
        using var doc = JsonDocument.Parse(json);

        var shards = new List<DatasetShard>();
        foreach (var file in doc.RootElement.GetProperty("parquet_files").EnumerateArray())
        {
            string? fileSplit = file.TryGetProperty("split", out var sp) ? sp.GetString() : null;
            if (fileSplit != Split) continue;

            string? fileUrl = file.TryGetProperty("url", out var u) ? u.GetString() : null;
            string? filename = file.TryGetProperty("filename", out var fn) ? fn.GetString() : null;
            long? size = file.TryGetProperty("size", out var sz) ? sz.GetInt64() : null;
            if (fileUrl is null || filename is null) continue;

            string name = $"{DatasetName}_{Path.GetFileNameWithoutExtension(filename)}";
            shards.Add(new DatasetShard(name, fileUrl, size));
        }
        shards.Sort((a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
        return shards;
    }

    public async Task<Stream> DownloadShardAsync(DatasetShard shard, CancellationToken ct)
    {
        using var response = await _http.GetAsync(shard.RemoteKey, HttpCompletionOption.ResponseHeadersRead, ct);
        response.EnsureSuccessStatusCode();
        // Stream to temp file to avoid OOM on large shards
        var tmp = new FileStream(Path.GetTempFileName(), FileMode.Create, FileAccess.ReadWrite,
            FileShare.None, 81920, FileOptions.DeleteOnClose | FileOptions.SequentialScan);
        await response.Content.CopyToAsync(tmp, ct);
        tmp.Position = 0;
        _logger.LogInformation("  Downloaded {Size:F1} MB", tmp.Length / 1e6);
        return tmp;
    }

    public IReadOnlyList<Sample> ParseShard(Stream stream, DatasetShard shard)
    {
        var samples = new List<Sample>();
        using var reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();

        var dataFields = reader.Schema.GetDataFields();
        _logger.LogInformation("  Parquet schema: {Fields}",
            string.Join(", ", dataFields.Select(f => $"{f.Path}:{f.ClrType.Name}")));
        _logger.LogInformation("  Row groups: {Count}", reader.RowGroupCount);

        var idField = FindField(dataFields, GetIdColumnName());
        var textField = FindField(dataFields, GetTextColumnName());
        // HF parquet nests audio as struct: audio/bytes, audio/path
        var audioField = FindField(dataFields, "audio/bytes") ?? FindField(dataFields, "audio.bytes");

        if (idField is null || textField is null || audioField is null)
        {
            _logger.LogWarning("  Missing required columns: id={Id}, text={Text}, audio={Audio}",
                idField?.Path.ToString() ?? "NOT FOUND", textField?.Path.ToString() ?? "NOT FOUND", audioField?.Path.ToString() ?? "NOT FOUND");
            return samples;
        }

        for (int rowGroup = 0; rowGroup < reader.RowGroupCount; rowGroup++)
        {
            using var rgReader = reader.OpenRowGroupReader(rowGroup);

            var ids = ReadColumn<string>(rgReader, idField);
            var texts = ReadColumn<string>(rgReader, textField);
            var audioData = ReadColumn<byte[]>(rgReader, audioField);

            if (ids is null || texts is null || audioData is null) continue;

            for (int i = 0; i < ids.Length; i++)
            {
                string? id = ids[i];
                string? text = texts[i];
                byte[]? audio = audioData[i];
                if (id is null || text is null || audio is null) continue;

                string normalized = NormalizeTranscript(text);
                if (normalized.Length < 2) continue;

                float[]? pcm = DecodeAudioToPcm(audio);
                if (pcm is null || pcm.Length < MinAudioSamples || pcm.Length > MaxAudioSamples) continue;

                int[] tokenIds = CharTokenizer.Encode(normalized);
                if (tokenIds.Length == 0) continue;

                try
                {
                    var (melValues, frames) = _mel.Compute(pcm);
                    samples.Add(new Sample
                    {
                        Id = $"{DatasetName}_{id}",
                        MelBins = (short)_mel.MelBins,
                        Frames = (short)frames,
                        MelData = _mel.ToBytes(melValues),
                        TokenIds = tokenIds.ToList(),
                        SourceShard = shard.Name,
                        Trainable = true,
                        Dataset = DatasetName,
                        Transcript = normalized,
                    });
                }
                catch (ArgumentException)
                {
                    // Audio too short for mel computation
                }
            }
        }

        return samples;
    }

    protected abstract string GetIdColumnName();
    protected abstract string GetTextColumnName();

    protected virtual string NormalizeTranscript(string text)
    {
        // Lowercase, strip punctuation except apostrophe, collapse whitespace
        text = text.ToLowerInvariant();
        text = Regex.Replace(text, @"[^a-z\s']", "");
        text = Regex.Replace(text, @"\s+", " ").Trim();
        return text;
    }

    [ThreadStatic] private static FlacStreamDecoder? _flacDecoder;

    protected float[]? DecodeAudioToPcm(byte[] audioBytes)
    {
        if (audioBytes.Length < 4) return null;
        try
        {
            if (audioBytes[0] == 'f' && audioBytes[1] == 'L' &&
                audioBytes[2] == 'a' && audioBytes[3] == 'C')
            {
                _flacDecoder ??= new FlacStreamDecoder();
                return _flacDecoder.DecodeToFloat32Mono(audioBytes);
            }

            if (audioBytes[0] == 'R' && audioBytes[1] == 'I' &&
                audioBytes[2] == 'F' && audioBytes[3] == 'F')
                return DecodeWav(audioBytes);

            // OGG/Vorbis: magic bytes "OggS"
            if (audioBytes[0] == 'O' && audioBytes[1] == 'g' &&
                audioBytes[2] == 'g' && audioBytes[3] == 'S')
                return DecodeOgg(audioBytes);

            return null;
        }
        catch { return null; }
    }

    private static float[]? DecodeOgg(byte[] data)
    {
        using var ms = new MemoryStream(data);
        using var vorbis = new NVorbis.VorbisReader(ms);
        int sampleRate = vorbis.SampleRate;
        int channels = vorbis.Channels;
        int totalSamples = (int)(vorbis.TotalSamples * channels);
        var buf = new float[totalSamples];
        int read = vorbis.ReadSamples(buf, 0, totalSamples);

        // Downmix to mono
        int monoCount = read / channels;
        var pcm = new float[monoCount];
        for (int i = 0; i < monoCount; i++)
        {
            float sum = 0;
            for (int ch = 0; ch < channels; ch++)
                sum += buf[i * channels + ch];
            pcm[i] = sum / channels;
        }
        return pcm;
    }

    private static float[]? DecodeWav(byte[] data)
    {
        int pos = 12;
        int sampleRate = 0, numChannels = 0;
        ushort bitsPerSample = 0;
        int dataOffset = -1, dataSize = 0;

        while (pos + 8 <= data.Length)
        {
            string chunkId = System.Text.Encoding.ASCII.GetString(data, pos, 4);
            int chunkSize = BitConverter.ToInt32(data, pos + 4);
            if (chunkId == "fmt ")
            {
                numChannels = BitConverter.ToUInt16(data, pos + 10);
                sampleRate = BitConverter.ToInt32(data, pos + 12);
                bitsPerSample = BitConverter.ToUInt16(data, pos + 22);
            }
            else if (chunkId == "data")
            {
                dataOffset = pos + 8;
                dataSize = chunkSize;
                break;
            }
            pos += 8 + chunkSize;
            if (chunkSize % 2 != 0) pos++;
        }

        if (dataOffset < 0 || bitsPerSample != 16 || numChannels == 0) return null;

        int sampleCount = Math.Min(dataSize, data.Length - dataOffset) / (2 * numChannels);
        var pcm = new float[sampleCount];
        int bytePos = dataOffset;
        for (int i = 0; i < sampleCount; i++)
        {
            pcm[i] = BitConverter.ToInt16(data, bytePos) / 32768f;
            bytePos += 2 * numChannels;
        }
        return pcm;
    }

    private static DataField? FindField(DataField[] fields, string name) =>
        fields.FirstOrDefault(f => f.Path.ToString().Equals(name, StringComparison.OrdinalIgnoreCase));

    private T?[]? ReadColumn<T>(ParquetRowGroupReader rgReader, DataField field)
    {
        try
        {
            var col = rgReader.ReadColumnAsync(field).GetAwaiter().GetResult();
            return col.Data.Cast<T?>().ToArray();
        }
        catch (Exception ex)
        {
            _logger.LogWarning("  Failed to read column '{Path}': {Msg}", field.Path, ex.Message);
            return null;
        }
    }

}