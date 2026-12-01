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
        var ms = new MemoryStream();
        using var response = await _http.GetAsync(shard.RemoteKey, ct);
        response.EnsureSuccessStatusCode();
        await response.Content.CopyToAsync(ms, ct);
        ms.Position = 0;
        _logger.LogInformation("  Downloaded {Size:F1} MB", ms.Length / 1e6);
        return ms;
    }

    public IReadOnlyList<Sample> ParseShard(Stream stream, DatasetShard shard)
    {
        var samples = new List<Sample>();
        using var reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();

        _logger.LogInformation("  Parquet schema: {Fields}",
            string.Join(", ", reader.Schema.GetDataFields().Select(f => $"{f.Path}:{f.ClrType.Name}")));
        _logger.LogInformation("  Row groups: {Count}", reader.RowGroupCount);

        for (int rowGroup = 0; rowGroup < reader.RowGroupCount; rowGroup++)
        {
            using var rgReader = reader.OpenRowGroupReader(rowGroup);

            var ids = ReadStringColumn(rgReader, GetIdColumnName());
            var texts = ReadStringColumn(rgReader, GetTextColumnName());
            var audioData = ReadAudioColumn(rgReader);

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

    /// <summary>
    /// Decode audio bytes (FLAC/WAV/OGG from parquet) to mono PCM float[] at the mel transform's sample rate.
    /// HF parquet stores audio as {"bytes": ..., "path": ...} struct with raw codec bytes.
    /// </summary>
    protected virtual float[]? DecodeAudioToPcm(byte[] audioBytes)
    {
        // HF parquet audio is typically WAV (PCM16 LE) wrapped for the datasets library.
        // Try WAV decode first, which covers LibriSpeech (originally FLAC, re-encoded to WAV in parquet).
        return TryDecodeWav(audioBytes);
    }

    protected static float[]? TryDecodeWav(byte[] data)
    {
        if (data.Length < 44) return null;

        // Check RIFF header
        if (data[0] != 'R' || data[1] != 'I' || data[2] != 'F' || data[3] != 'F') return null;
        if (data[8] != 'W' || data[9] != 'A' || data[10] != 'V' || data[11] != 'E') return null;

        // Find "fmt " chunk
        int pos = 12;
        int sampleRate = 0, bitsPerSample = 0, numChannels = 0;
        int dataOffset = -1, dataSize = 0;

        while (pos + 8 <= data.Length)
        {
            string chunkId = System.Text.Encoding.ASCII.GetString(data, pos, 4);
            int chunkSize = BitConverter.ToInt32(data, pos + 4);

            if (chunkId == "fmt ")
            {
                numChannels = BitConverter.ToInt16(data, pos + 10);
                sampleRate = BitConverter.ToInt32(data, pos + 12);
                bitsPerSample = BitConverter.ToInt16(data, pos + 22);
            }
            else if (chunkId == "data")
            {
                dataOffset = pos + 8;
                dataSize = chunkSize;
                break;
            }

            pos += 8 + chunkSize;
            if (chunkSize % 2 != 0) pos++; // pad byte
        }

        if (dataOffset < 0 || bitsPerSample != 16 || numChannels == 0 || sampleRate == 0) return null;

        int sampleCount = Math.Min(dataSize, data.Length - dataOffset) / (2 * numChannels);
        var pcm = new float[sampleCount];
        int bytePos = dataOffset;

        for (int i = 0; i < sampleCount; i++)
        {
            // Take first channel only (mono mix)
            short sample = BitConverter.ToInt16(data, bytePos);
            pcm[i] = sample / 32768f;
            bytePos += 2 * numChannels;
        }

        return pcm;
    }

    private string[]? ReadStringColumn(ParquetRowGroupReader rgReader, string name)
    {
        try
        {
            var col = rgReader.ReadColumnAsync(new DataField<string>(name)).GetAwaiter().GetResult();
            return col.Data.Cast<string>().ToArray();
        }
        catch (Exception ex)
        {
            _logger.LogWarning("  Failed to read column '{Name}': {Msg}", name, ex.Message);
            return null;
        }
    }

    private byte[]?[]? ReadAudioColumn(ParquetRowGroupReader rgReader)
    {
        // HF parquet stores audio as a struct column {bytes: binary, path: string}
        // Parquet.Net flattens nested columns with dot notation
        try
        {
            var col = rgReader.ReadColumnAsync(new DataField<byte[]>("audio.bytes")).GetAwaiter().GetResult();
            return col.Data.Cast<byte[]?>().ToArray();
        }
        catch (Exception ex1)
        {
            _logger.LogWarning("  Failed to read 'audio.bytes': {Msg}", ex1.Message);
            try
            {
                var col = rgReader.ReadColumnAsync(new DataField<byte[]>("audio")).GetAwaiter().GetResult();
                return col.Data.Cast<byte[]?>().ToArray();
            }
            catch (Exception ex2)
            {
                _logger.LogWarning("  Failed to read 'audio': {Msg}", ex2.Message);
                return null;
            }
        }
    }

}