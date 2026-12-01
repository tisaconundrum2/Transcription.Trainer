using System.Diagnostics;
using System.Formats.Tar;
using System.Runtime.InteropServices;
using System.Text.Json;
using Azure.Storage.Blobs;
using EFCore.BulkExtensions;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;

namespace Transcription.Importer;

public class Worker(
    ILogger<Worker> logger,
    IServiceScopeFactory scopeFactory,
    IConfiguration config) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var sw = Stopwatch.StartNew();
        var importConfig = config.GetSection("Import");
        string dataset = importConfig["Dataset"] ?? "fetchit-transcriptions";
        string azBlobConn = importConfig["AzBlobConnection"]
            ?? Environment.GetEnvironmentVariable("AZ_BLOB_CONNECTION")
            ?? throw new InvalidOperationException("Set Import:AzBlobConnection or AZ_BLOB_CONNECTION");
        string azBlobContainer = importConfig["AzBlobContainer"] ?? "mel-shards";

        var containerClient = new BlobContainerClient(azBlobConn, azBlobContainer);

        logger.LogInformation("Transcription Importer — Azure Blob → DB");
        logger.LogInformation("  Container: {Container}, Dataset: {Dataset}", azBlobContainer, dataset);

        // Find already-imported shards
        HashSet<string> importedShards;
        using (var scope = scopeFactory.CreateScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
            importedShards = (await db.Shards
                .Select(s => s.Name)
                .ToListAsync(stoppingToken))
                .ToHashSet();
        }
        logger.LogInformation("  {Count} shards already imported", importedShards.Count);

        // List blobs matching shard_*.tar
        var shardBlobs = new List<string>();
        await foreach (var blob in containerClient.GetBlobsAsync(Azure.Storage.Blobs.Models.BlobTraits.None, Azure.Storage.Blobs.Models.BlobStates.None, "shard_", stoppingToken))
        {
            if (blob.Name.EndsWith(".tar", StringComparison.OrdinalIgnoreCase))
                shardBlobs.Add(blob.Name);
        }
        shardBlobs.Sort();
        logger.LogInformation("  {Total} shard tars in blob, {New} new",
            shardBlobs.Count, shardBlobs.Count(b => !importedShards.Contains(Path.GetFileNameWithoutExtension(b))));

        int shardsImported = 0, totalSamples = 0;
        foreach (var blobName in shardBlobs)
        {
            stoppingToken.ThrowIfCancellationRequested();
            string shardName = Path.GetFileNameWithoutExtension(blobName);
            if (importedShards.Contains(shardName))
                continue;

            logger.LogInformation("Downloading {Blob}...", blobName);
            var blobClient = containerClient.GetBlobClient(blobName);

            using var ms = new MemoryStream();
            await blobClient.DownloadToAsync(ms, stoppingToken);
            ms.Position = 0;
            long sizeBytes = ms.Length;

            var samples = ParseShardTar(ms, shardName, dataset);
            if (samples.Count == 0)
            {
                logger.LogWarning("  {Shard}: no valid samples, skipping", shardName);
                continue;
            }

            long totalFrames = samples.Sum(s => (long)s.Frames);
            var shard = new Shard
            {
                Name = shardName,
                SampleCount = samples.Count,
                TotalFrames = totalFrames,
                SizeBytes = sizeBytes,
            };

            using (var scope = scopeFactory.CreateScope())
            {
                var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
                await db.BulkInsertAsync(samples, cancellationToken: stoppingToken);
                await db.Shards.AddAsync(shard, stoppingToken);
                await db.SaveChangesAsync(stoppingToken);
            }

            shardsImported++;
            totalSamples += samples.Count;
            logger.LogInformation("  {Shard}: {Count} samples, {Frames} frames, {Size:F1} MB",
                shardName, samples.Count, totalFrames, sizeBytes / 1e6);
        }

        logger.LogInformation("Import complete in {Min:F1} min — {Shards} shards, {Samples} samples",
            sw.Elapsed.TotalMinutes, shardsImported, totalSamples);
    }

    private List<Sample> ParseShardTar(Stream stream, string shardName, string dataset)
    {
        var samples = new List<Sample>();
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
                    logger.LogWarning("  Skipping {Key}: bad metadata JSON — {Msg}", key, ex.Message);
                }
            }
        }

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
                Id = meta.id ?? $"{shardName}_{key}",
                MelBins = (short)melBins,
                Frames = (short)frames,
                MelData = melBytes,
                TokenIds = meta.token_ids?.ToList() ?? [],
                SourceShard = shardName,
                Trainable = true,
                Dataset = dataset,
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
