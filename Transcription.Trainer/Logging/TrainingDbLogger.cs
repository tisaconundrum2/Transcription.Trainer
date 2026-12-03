using System.Collections.Concurrent;
using Transcription.Trainer.Data;

namespace Transcription.Trainer.Logging;

public sealed class TrainingDbLogger : ILogger
{
    private readonly string _category;
    private readonly IServiceScopeFactory _scopeFactory;
    private readonly TrainingDbLoggerProvider _provider;

    public TrainingDbLogger(string category, IServiceScopeFactory scopeFactory, TrainingDbLoggerProvider provider)
    {
        _category = category;
        _scopeFactory = scopeFactory;
        _provider = provider;
    }

    public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) => logLevel >= LogLevel.Information && _provider.RunId != Guid.Empty;

    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        if (!IsEnabled(logLevel)) return;

        var message = formatter(state, exception);
        if (string.IsNullOrWhiteSpace(message)) return;

        var entry = new TrainingLog
        {
            TrainingRunId = _provider.RunId,
            Timestamp = DateTime.UtcNow,
            Level = logLevel.ToString(),
            Message = message,
        };

        _provider.Enqueue(entry);
    }
}

public sealed class TrainingDbLoggerProvider : ILoggerProvider
{
    private readonly IServiceScopeFactory _scopeFactory;
    private readonly ConcurrentQueue<TrainingLog> _queue = new();
    private readonly Task _flushTask;
    private readonly CancellationTokenSource _cts = new();

    // Set by Worker once the run is created/resumed
    public Guid RunId { get; set; }

    public TrainingDbLoggerProvider(IServiceScopeFactory scopeFactory)
    {
        _scopeFactory = scopeFactory;
        _flushTask = Task.Run(FlushLoopAsync);
    }

    public ILogger CreateLogger(string categoryName) =>
        new TrainingDbLogger(categoryName, _scopeFactory, this);

    internal void Enqueue(TrainingLog entry) => _queue.Enqueue(entry);

    public Task FlushNowAsync() => FlushAsync();

    private async Task FlushLoopAsync()
    {
        while (!_cts.Token.IsCancellationRequested)
        {
            await Task.Delay(1000, _cts.Token).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
            await FlushAsync();
        }
    }

    private async Task FlushAsync()
    {
        if (_queue.IsEmpty) return;

        var batch = new List<TrainingLog>();
        while (_queue.TryDequeue(out var entry))
            batch.Add(entry);

        if (batch.Count == 0) return;

        try
        {
            await using var scope = _scopeFactory.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();
            db.TrainingLogs.AddRange(batch);
            await db.SaveChangesAsync();
        }
        catch
        {
            // Don't crash the app if DB write fails — logs are best-effort
        }
    }

    public void Dispose()
    {
        _cts.Cancel();
        try { _flushTask.Wait(3000); } catch { }
        _cts.Dispose();
    }
}
