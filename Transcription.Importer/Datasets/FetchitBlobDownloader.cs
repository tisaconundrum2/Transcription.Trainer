using System.Formats.Tar;
using System.Text.Json;
using Azure.Storage.Blobs;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;

namespace Transcription.Importer.Datasets;

public class FetchitBlobDownloader : IDatasetDownloader
{
    private readonly BlobContainerClient _container;
    private readonly ILogger<FetchitBlobDownloader> _logger;

    public string DatasetName => "fetchit-transcriptions";

    public FetchitBlobDownloader(BlobContainerClient container, ILogger<FetchitBlobDownloader> logger)
    {
        _container = container;
        _logger = logger;
    }

    public async Task<IReadOnlyList<DatasetShard>> ListShardsAsync(CancellationToken ct)
    {
        var shards = new List<DatasetShard>();
        await foreach (var blob in _container.GetBlobsAsync(
            Azure.Storage.Blobs.Models.BlobTraits.None,
            Azure.Storage.Blobs.Models.BlobStates.None, "shard_", ct))
        {
            if (blob.Name.EndsWith(".tar", StringComparison.OrdinalIgnoreCase))
            {
                string name = Path.GetFileNameWithoutExtension(blob.Name);
                shards.Add(new DatasetShard(name, blob.Name, blob.Properties?.ContentLength));
            }
        }
        shards.Sort((a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
        return shards;
    }

    public async Task<Stream> DownloadShardAsync(DatasetShard shard, CancellationToken ct)
    {
        var blobClient = _container.GetBlobClient(shard.RemoteKey);
        var ms = new MemoryStream();
        await blobClient.DownloadToAsync(ms, ct);
        ms.Position = 0;
        return ms;
    }

    public IReadOnlyList<Sample> ParseShard(Stream stream, DatasetShard shard)
    {
        // Tar contains pairs: {key}.f32 (raw LE float32 mel) + {key}.json (metadata)
        var melBuffers = new Dictionary<string, byte[]>();
        var metadataEntries = new Dictionary<string, ShardEntryMetadata>();

        using var reader = new TarReader(stream);
        while (reader.GetNextEntry() is { } entry)
        {
            if (entry.DataStream is null) continue;

            using var entryMs = new MemoryStream();
            entry.DataStream.CopyTo(entryMs);
            byte[] data = entryMs.ToArray();

            string name = entry.Name;
            string key = Path.GetFileNameWithoutExtension(name);

            if (name.EndsWith(".f32", StringComparison.Ordinal))
            {
                melBuffers[key] = data;
            }
            else if (name.EndsWith(".json", StringComparison.Ordinal))
            {
                try
                {
                    var meta = JsonSerializer.Deserialize<ShardEntryMetadata>(data);
                    if (meta is not null)
                        metadataEntries[key] = meta;
                }
                catch (JsonException ex)
                {
                    _logger.LogWarning("  Skipping {Key}: bad metadata JSON — {Msg}", key, ex.Message);
                }
            }
        }

        var samples = new List<Sample>();
        foreach (var (key, meta) in metadataEntries)
        {
            if (!melBuffers.TryGetValue(key, out var melBytes)) continue;
            if (meta.shape is not { Length: 2 }) continue;

            int melBins = meta.shape[0];
            int frames = meta.shape[1];
            if (melBins <= 0 || frames <= 0) continue;
            if (melBytes.Length != melBins * frames * sizeof(float)) continue;

            samples.Add(new Sample
            {
                Id = meta.id ?? $"{shard.Name}_{key}",
                MelBins = (short)melBins,
                Frames = (short)frames,
                MelData = melBytes,
                TokenIds = meta.token_ids?.ToList() ?? [],
                SourceShard = shard.Name,
                Trainable = true,
                Dataset = DatasetName,
            });
        }

        return samples;
    }

    private sealed class ShardEntryMetadata
    {
        public int version { get; set; }
        public string? id { get; set; }
        public int[]? shape { get; set; }
        public string? dtype { get; set; }
        public int[]? token_ids { get; set; }
    }
}
