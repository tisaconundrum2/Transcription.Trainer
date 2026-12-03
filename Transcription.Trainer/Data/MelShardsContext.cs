using System;
using System.Collections.Generic;
using Microsoft.EntityFrameworkCore;

namespace Transcription.Trainer.Data;

public partial class MelShardsContext : DbContext
{
    public MelShardsContext(DbContextOptions<MelShardsContext> options)
        : base(options)
    {
    }

    public virtual DbSet<Sample> Samples { get; set; }

    public virtual DbSet<Shard> Shards { get; set; }

    public virtual DbSet<TrainingRun> TrainingRuns { get; set; }

    public virtual DbSet<Checkpoint> Checkpoints { get; set; }

    public virtual DbSet<TrainingLog> TrainingLogs { get; set; }

    public virtual DbSet<BatchLoss> BatchLosses { get; set; }

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Sample>(entity =>
        {
            entity.HasKey(e => e.Id).HasName("samples_pkey");

            entity.ToTable("samples");

            entity.HasIndex(e => e.Frames, "idx_samples_frames");

            entity.HasIndex(e => e.Dataset, "idx_samples_dataset");

            entity.HasIndex(e => e.SourceShard, "idx_samples_shard");

            entity.HasIndex(e => e.SourceShard, "idx_samples_source_shard");

            entity.Property(e => e.Id).HasColumnName("id");
            entity.Property(e => e.CreatedAt)
                .HasDefaultValueSql("now()")
                .HasColumnName("created_at");
            entity.Property(e => e.Frames).HasColumnName("frames");
            entity.Property(e => e.MelBins).HasColumnName("mel_bins");
            entity.Property(e => e.MelData).HasColumnName("mel_data");
            entity.Property(e => e.SourceShard).HasColumnName("source_shard");
            entity.Property(e => e.TokenIds).HasColumnName("token_ids");
            entity.Property(e => e.Trainable)
                .HasDefaultValue(true)
                .HasColumnName("trainable");
            entity.Property(e => e.Transcript).HasColumnName("transcript");
            entity.Property(e => e.Dataset).HasColumnName("dataset");
        });

        modelBuilder.Entity<Shard>(entity =>
        {
            entity.HasKey(e => e.Name).HasName("shards_pkey");

            entity.ToTable("shards");

            entity.Property(e => e.Name).HasColumnName("name");
            entity.Property(e => e.ImportedAt)
                .HasDefaultValueSql("now()")
                .HasColumnName("imported_at");
            entity.Property(e => e.SampleCount).HasColumnName("sample_count");
            entity.Property(e => e.SizeBytes).HasColumnName("size_bytes");
            entity.Property(e => e.TotalFrames).HasColumnName("total_frames");
        });

        modelBuilder.Entity<TrainingRun>(entity =>
        {
            entity.HasKey(e => e.Id).HasName("training_runs_pkey");

            entity.ToTable("training_runs");

            entity.Property(e => e.Id).HasColumnName("id");
            entity.Property(e => e.Config)
                .HasColumnType("jsonb")
                .HasColumnName("config");
            entity.Property(e => e.RunName).HasColumnName("run_name");
            entity.Property(e => e.SampleCount).HasColumnName("sample_count");
            entity.Property(e => e.ShardCount).HasColumnName("shard_count");
            entity.Property(e => e.StartedAt)
                .HasDefaultValueSql("now()")
                .HasColumnName("started_at");
            entity.Property(e => e.CompletedAt).HasColumnName("completed_at");
            entity.Property(e => e.CurrentEpoch).HasColumnName("current_epoch");
            entity.Property(e => e.CurrentBatch).HasColumnName("current_batch");
            entity.Property(e => e.TotalBatches).HasColumnName("total_batches");
            entity.Property(e => e.CurrentLoss).HasColumnName("current_loss");
            entity.Property(e => e.MetricsJson).HasColumnName("metrics_json");
            entity.Property(e => e.BestLoss).HasColumnName("best_loss");
            entity.Property(e => e.Status).HasColumnName("status");
            entity.Property(e => e.CorrelationId).HasColumnName("correlation_id");
            entity.HasIndex(e => e.CorrelationId, "idx_training_runs_correlation").IsUnique().HasFilter("correlation_id IS NOT NULL");
        });

        modelBuilder.Entity<Checkpoint>(entity =>
        {
            entity.HasKey(e => e.Id).HasName("checkpoints_pkey");

            entity.ToTable("checkpoints");

            entity.HasIndex(e => new { e.TrainingRunId, e.Epoch }, "idx_checkpoints_run_epoch");
            entity.HasIndex(e => new { e.TrainingRunId, e.CreatedAt }, "idx_checkpoints_run_created");
            entity.HasIndex(e => new { e.TrainingRunId, e.IsBest }, "idx_checkpoints_run_best")
                .HasFilter("is_best = true");

            entity.Property(e => e.Id).HasColumnName("id");
            entity.Property(e => e.TrainingRunId).HasColumnName("training_run_id");
            entity.Property(e => e.Epoch).HasColumnName("epoch");
            entity.Property(e => e.TrainLoss).HasColumnName("train_loss");
            entity.Property(e => e.LearningRate).HasColumnName("learning_rate");
            entity.Property(e => e.BatchesTrained).HasColumnName("batches_trained");
            entity.Property(e => e.SamplesTrained).HasColumnName("samples_trained");
            entity.Property(e => e.ModelData).HasColumnName("model_data");
            entity.Property(e => e.OptimizerData).HasColumnName("optimizer_data");
            entity.Property(e => e.OnnxData).HasColumnName("onnx_data");
            entity.Property(e => e.IsBest).HasColumnName("is_best");
            entity.Property(e => e.CreatedAt)
                .HasDefaultValueSql("now()")
                .HasColumnName("created_at");

            entity.HasOne(e => e.TrainingRun)
                .WithMany(e => e.Checkpoints)
                .HasForeignKey(e => e.TrainingRunId);
        });

        modelBuilder.Entity<TrainingLog>(entity =>
        {
            entity.ToTable("training_logs");
            entity.HasKey(e => e.Id).HasName("training_logs_pkey");
            entity.Property(e => e.Id).HasColumnName("id");
            entity.Property(e => e.TrainingRunId).HasColumnName("training_run_id");
            entity.Property(e => e.Timestamp)
                .HasDefaultValueSql("now()")
                .HasColumnName("timestamp");
            entity.Property(e => e.Level).HasColumnName("level");
            entity.Property(e => e.Message).HasColumnName("message");
            entity.HasOne(e => e.TrainingRun)
                .WithMany()
                .HasForeignKey(e => e.TrainingRunId);
            entity.HasIndex(e => new { e.TrainingRunId, e.Id });
        });

        modelBuilder.Entity<BatchLoss>(entity =>
        {
            entity.ToTable("batch_losses");
            entity.HasKey(e => e.Id);
            entity.Property(e => e.Id).HasColumnName("id");
            entity.Property(e => e.TrainingRunId).HasColumnName("training_run_id");
            entity.Property(e => e.Epoch).HasColumnName("epoch");
            entity.Property(e => e.Batch).HasColumnName("batch");
            entity.Property(e => e.Loss).HasColumnName("loss");
            entity.Property(e => e.LearningRate).HasColumnName("learning_rate");
            entity.Property(e => e.Timestamp)
                .HasDefaultValueSql("now()")
                .HasColumnName("timestamp");
            entity.HasIndex(e => new { e.TrainingRunId, e.Batch });
        });

        OnModelCreatingPartial(modelBuilder);
    }

    partial void OnModelCreatingPartial(ModelBuilder modelBuilder);
}
