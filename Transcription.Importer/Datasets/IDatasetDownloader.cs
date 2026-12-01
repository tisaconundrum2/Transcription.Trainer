using Transcription.Trainer.Data;

namespace Transcription.Importer.Datasets;

public interface IDatasetDownloader
{
    string DatasetName { get; }

    Task<IReadOnlyList<DatasetShard>> ListShardsAsync(CancellationToken ct);

    Task<Stream> DownloadShardAsync(DatasetShard shard, CancellationToken ct);

    IReadOnlyList<Sample> ParseShard(Stream stream, DatasetShard shard);
}

public record DatasetShard(string Name, string RemoteKey, long? SizeBytes = null);
