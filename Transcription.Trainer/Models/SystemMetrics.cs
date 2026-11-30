namespace Transcription.Trainer.Models;

public class SystemMetrics
{
    public double RamUsedMb { get; set; }
    public double RamTotalMb { get; set; }
    public double CpuPercent { get; set; }
    public string? GpuName { get; set; }
    public double? GpuMemUsedMb { get; set; }
    public double? GpuMemTotalMb { get; set; }
    public double? GpuUtilPercent { get; set; }
    public int PoolSize { get; set; }
    public int PoolCapacity { get; set; }
    public bool PoolBackfilling { get; set; }
    public DateTime Timestamp { get; set; } = DateTime.UtcNow;
}
