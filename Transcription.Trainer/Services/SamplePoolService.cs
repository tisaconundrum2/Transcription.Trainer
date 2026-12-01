using System.Diagnostics;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Services;

public class SamplePoolService
{
    private readonly IServiceScopeFactory _scopeFactory;
    private readonly ILogger<SamplePoolService> _logger;
    private readonly GrassmannConfig _config;

    private readonly LinkedList<Sample> _pool = new();
    private readonly object _poolLock = new();
    private int _capacity;
    private List<string> _allIds = [];
    private int _windowOffset;
    private int _backfillChunkSize;
    private Task? _backfillTask;

    public SamplePoolService(IServiceScopeFactory scopeFactory, ILogger<SamplePoolService> logger, GrassmannConfig config)
    {
        _scopeFactory = scopeFactory;
        _logger = logger;
        _config = config;
    }

    public int Count { get { lock (_poolLock) return _pool.Count; } }
    public int Capacity => _capacity;
    public bool IsBackfilling => _backfillTask is not null && !_backfillTask.IsCompleted;

    public async Task InitializeAsync(CancellationToken ct)
    {
        _allIds = await LoadShuffledIdsAsync(ct);
        _windowOffset = 0;

        long avgBytes = await QueryAvgSampleBytesAsync(ct);
        _capacity = ComputePoolSize(_allIds.Count, avgBytes);
        int coldStartSize = ComputeColdStartSize(avgBytes);
        _backfillChunkSize = _capacity / 4;
        _logger.LogInformation("Pool capacity: {Capacity}, cold start: {ColdStart}, avg sample: {AvgKB}KB",
            _capacity, coldStartSize, avgBytes / 1024);

        var initial = await LoadSamplesAsync(0, coldStartSize, ct);
        _windowOffset = coldStartSize;
        lock (_poolLock)
            foreach (var s in initial)
                _pool.AddLast(s);

        int remaining = _capacity - coldStartSize;
        if (remaining > 0)
        {
            int chunk = Math.Min(_backfillChunkSize, remaining);
            _logger.LogInformation("Initial backfill started: loading {Count} samples", chunk);
            StartBackfill(chunk, ct);
        }
    }

    public async Task<List<Sample>?> TakeNextBatchAsync(CancellationToken ct)
    {
        await CollectCompletedBackfillAsync();

        int count;
        lock (_poolLock) count = _pool.Count;

        if (count == 0)
        {
            if (_backfillTask is not null)
            {
                _logger.LogInformation("Pool empty, waiting for backfill");
                await _backfillTask;
                await CollectCompletedBackfillAsync();
            }
            lock (_poolLock) count = _pool.Count;
            if (count == 0) { await Task.Delay(100, ct); return null; }
        }

        var batchSize = Math.Min(_config.BatchSize, count);
        var batch = new List<Sample>(batchSize);
        lock (_poolLock)
            for (int i = 0; i < batchSize; i++)
            {
                batch.Add(_pool.First!.Value);
                _pool.RemoveFirst();
            }

        MaybeStartBackfill(ct);
        return batch;
    }

    private void MaybeStartBackfill(CancellationToken ct)
    {
        if (_backfillTask is not null) return;

        int available;
        lock (_poolLock) available = _pool.Count;
        int deficit = _capacity - available;

        if (deficit >= _backfillChunkSize)
            StartBackfill(Math.Min(_backfillChunkSize, deficit), ct);
    }

    private void StartBackfill(int count, CancellationToken ct)
    {
        var capturedOffset = _windowOffset;
        _backfillTask = Task.Run(async () => await BackfillAsync(count, capturedOffset, ct));
    }

    private async Task CollectCompletedBackfillAsync()
    {
        if (_backfillTask is not null && _backfillTask.IsCompleted)
        {
            await _backfillTask;
            _backfillTask = null;
        }
    }

    private async Task BackfillAsync(int count, int windowOffset, CancellationToken ct)
    {
        var samples = await LoadSamplesAsync(windowOffset, count, ct);

        int added;
        lock (_poolLock)
        {
            int space = _capacity - _pool.Count;
            added = Math.Min(samples.Count, space);
            for (int i = 0; i < added; i++)
                _pool.AddLast(samples[i]);
        }

        _logger.LogInformation("Backfill: added {Count} samples, pool size: {Size}/{Capacity}",
            added, Count, _capacity);

        _windowOffset = windowOffset + samples.Count;
        if (_windowOffset >= _allIds.Count)
        {
            ShuffleInPlace(_allIds);
            _windowOffset = 0;
        }
    }

    private async Task<List<Sample>> LoadSamplesAsync(int windowOffset, int count, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        int skipPos = windowOffset % _allIds.Count;
        int toLoad = Math.Min(count, _allIds.Count);

        _logger.LogInformation("Loading {Count} samples (window offset {Offset})", toLoad, skipPos);

        var query = db.Samples.Where(s => s.Trainable);
        if (!string.IsNullOrEmpty(_config.Dataset))
            query = query.Where(s => _config.DatasetList.Contains(s.Dataset));
        var samples = await query
            .OrderBy(s => s.Id)
            .Skip(skipPos)
            .Take(toLoad)
            .AsNoTracking()
            .ToListAsync(ct);

        ShuffleInPlace(samples);

        _logger.LogInformation("Loaded {Count} samples into RAM ({MB}MB)",
            samples.Count, GC.GetTotalMemory(false) / (1024 * 1024));

        return samples;
    }

    public async Task QuarantineSamplesAsync(List<string> sampleIds, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
        await db.Samples
            .Where(s => sampleIds.Contains(s.Id))
            .ExecuteUpdateAsync(s => s.SetProperty(x => x.Trainable, false), ct);

        // Remove from ID list so they're never backfilled again
        lock (_poolLock)
            _allIds.RemoveAll(id => sampleIds.Contains(id));
    }

    public async Task<int> CountTrainableSamplesAsync(CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
        var query = db.Samples.Where(s => s.Trainable);
        if (!string.IsNullOrEmpty(_config.Dataset))
            query = query.Where(s => _config.DatasetList.Contains(s.Dataset));
        return await query.CountAsync(ct);
    }

    private async Task<List<string>> LoadShuffledIdsAsync(CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

        var query = db.Samples.Where(s => s.Trainable);
        if (!string.IsNullOrEmpty(_config.Dataset))
            query = query.Where(s => _config.DatasetList.Contains(s.Dataset));
        var ids = await query
            .Select(s => s.Id)
            .ToListAsync(ct);

        ShuffleInPlace(ids);
        return ids;
    }

    private async Task<long> QueryAvgSampleBytesAsync(CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
        var query = db.Samples.Where(s => s.Trainable);
        if (!string.IsNullOrEmpty(_config.Dataset))
            query = query.Where(s => _config.DatasetList.Contains(s.Dataset));
        var avg = await query.AverageAsync(s => (double)s.MelData.Length, ct);
        return Math.Max((long)avg + 250, 1024);
    }

    private static int ComputePoolSize(int totalSamples, long avgSampleBytes)
    {
        var gcInfo = GC.GetGCMemoryInfo();
        long totalRam = gcInfo.TotalAvailableMemoryBytes;
        long usedRam = Process.GetCurrentProcess().WorkingSet64;
        long availableRam = totalRam - usedRam;
        long budget = (long)(availableRam * 0.60);
        int maxSamples = (int)Math.Min(totalSamples, budget / avgSampleBytes);
        return Math.Max(maxSamples, 32);
    }

    private int ComputeColdStartSize(long avgSampleBytes)
    {
        var gcInfo = GC.GetGCMemoryInfo();
        long totalRam = gcInfo.TotalAvailableMemoryBytes;
        long usedRam = Process.GetCurrentProcess().WorkingSet64;
        long availableRam = totalRam - usedRam;
        long coldBudget = (long)(availableRam * 0.10);
        int coldSamples = (int)(coldBudget / avgSampleBytes);
        return Math.Clamp(coldSamples, _config.BatchSize, _capacity);
    }

    private static void ShuffleInPlace<T>(List<T> list)
    {
        var rng = new Random();
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }
}
