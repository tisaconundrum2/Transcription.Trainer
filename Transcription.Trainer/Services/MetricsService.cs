using System.Diagnostics;
using Transcription.Trainer.Models;
using TorchSharp;

namespace Transcription.Trainer.Services;

public class MetricsService
{
    private double? _lastCpuTime;
    private DateTime _lastCpuCheck = DateTime.MinValue;

    public SystemMetrics Collect(SamplePoolService? pool = null)
    {
        var proc = Process.GetCurrentProcess();
        var gcInfo = GC.GetGCMemoryInfo();

        var metrics = new SystemMetrics
        {
            RamUsedMb = proc.WorkingSet64 / (1024.0 * 1024.0),
            RamTotalMb = gcInfo.TotalAvailableMemoryBytes / (1024.0 * 1024.0),
            PoolSize = pool?.Count ?? 0,
            PoolCapacity = pool?.Capacity ?? 0,
            PoolBackfilling = pool?.IsBackfilling ?? false,
            CpuPercent = GetCpuPercent(proc),
        };

        if (torch.cuda.is_available())
        {
            try
            {
                var psi = new ProcessStartInfo("nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits")
                {
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                using var p = Process.Start(psi);
                if (p is not null)
                {
                    var output = p.StandardOutput.ReadToEnd().Trim();
                    p.WaitForExit(2000);
                    var parts = output.Split(',', StringSplitOptions.TrimEntries);
                    if (parts.Length >= 4)
                    {
                        metrics.GpuName = parts[0];
                        if (double.TryParse(parts[1], out var memUsed))
                            metrics.GpuMemUsedMb = memUsed;
                        if (double.TryParse(parts[2], out var memTotal))
                            metrics.GpuMemTotalMb = memTotal;
                        if (double.TryParse(parts[3], out var util))
                            metrics.GpuUtilPercent = util;
                    }
                }
            }
            catch { }
        }

        return metrics;
    }

    private double GetCpuPercent(Process proc)
    {
        var now = DateTime.UtcNow;
        var cpuTime = proc.TotalProcessorTime.TotalMilliseconds;
        if (_lastCpuTime is null || (now - _lastCpuCheck).TotalSeconds < 0.5)
        {
            _lastCpuTime = cpuTime;
            _lastCpuCheck = now;
            return 0;
        }
        var elapsed = (now - _lastCpuCheck).TotalMilliseconds;
        var cpuDelta = cpuTime - _lastCpuTime.Value;
        _lastCpuTime = cpuTime;
        _lastCpuCheck = now;
        return Math.Min(100, cpuDelta / elapsed / Environment.ProcessorCount * 100);
    }
}
