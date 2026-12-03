using System.Diagnostics;
using EFCore.BulkExtensions;
using Microsoft.EntityFrameworkCore;
using Transcription.Importer.Datasets;
using Transcription.Trainer.Data;

namespace Transcription.Importer;

public class Worker(
    ILogger<Worker> logger,
    IServiceScopeFactory scopeFactory,
    IConfiguration config,
    IHostApplicationLifetime lifetime,
    IEnumerable<IDatasetDownloader> downloaders) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var sw = Stopwatch.StartNew();
        int maxShards = config.GetValue("Import:MaxShards", int.MaxValue);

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

        int grandTotalShards = 0, grandTotalSamples = 0;

        foreach (var downloader in downloaders)
        {
            try
            {
            logger.LogInformation("Starting dataset: {Dataset}", downloader.DatasetName);

            var allShards = await downloader.ListShardsAsync(stoppingToken);
            var newShards = allShards.Where(s => !importedShards.Contains(s.Name)).ToList();
            if (maxShards < int.MaxValue)
                newShards = newShards.Take(maxShards).ToList();
            logger.LogInformation("  {Total} shards found, {New} new, processing {Processing}",
                allShards.Count, newShards.Count, newShards.Count);

            int shardsImported = 0, totalSamples = 0;
            foreach (var shard in newShards)
            {
                stoppingToken.ThrowIfCancellationRequested();

                logger.LogInformation("Downloading {Shard}...", shard.Name);
                using var stream = await downloader.DownloadShardAsync(shard, stoppingToken);
                long sizeBytes = stream.Length;

                var samples = downloader.ParseShard(stream, shard);
                if (samples.Count == 0)
                {
                    logger.LogWarning("  {Shard}: no valid samples, skipping", shard.Name);
                    continue;
                }

                long totalFrames = samples.Sum(s => (long)s.Frames);
                var shardRecord = new Shard
                {
                    Name = shard.Name,
                    SampleCount = samples.Count,
                    TotalFrames = totalFrames,
                    SizeBytes = sizeBytes,
                };

                using (var scope = scopeFactory.CreateScope())
                {
                    var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
                    await db.BulkInsertAsync(samples.ToList(), cancellationToken: stoppingToken);
                    await db.Shards.AddAsync(shardRecord, stoppingToken);
                    await db.SaveChangesAsync(stoppingToken);
                }

                importedShards.Add(shard.Name);
                shardsImported++;
                totalSamples += samples.Count;
                logger.LogInformation("  {Shard}: {Count} samples, {Frames} frames, {Size:F1} MB",
                    shard.Name, samples.Count, totalFrames, sizeBytes / 1e6);
            }

            logger.LogInformation("Dataset {Dataset} complete — {Shards} shards, {Samples} samples",
                downloader.DatasetName, shardsImported, totalSamples);
            grandTotalShards += shardsImported;
            grandTotalSamples += totalSamples;
            }
            catch (Exception ex) when (!stoppingToken.IsCancellationRequested)
            {
                Console.Error.WriteLine($"[IMPORT ERROR] Dataset {downloader.DatasetName} failed: {ex}");
                logger.LogError(ex, "Dataset {Dataset} failed: {Message}", downloader.DatasetName, ex.Message);
            }
        }

        logger.LogInformation("All imports complete in {Min:F1} min — {Shards} shards, {Samples} samples",
            sw.Elapsed.TotalMinutes, grandTotalShards, grandTotalSamples);

        lifetime.StopApplication();
    }
}
