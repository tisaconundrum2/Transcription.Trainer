using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    public partial class GuidPrimaryKey : Migration
    {
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            // Preserves training_runs and checkpoints, clears logs and batch_losses
            migrationBuilder.Sql(@"
                -- Clear expendable data
                TRUNCATE TABLE training_logs;
                TRUNCATE TABLE batch_losses;

                -- Drop FKs
                ALTER TABLE checkpoints DROP CONSTRAINT IF EXISTS ""FK_checkpoints_training_runs_training_run_id"";
                ALTER TABLE training_logs DROP CONSTRAINT IF EXISTS ""FK_training_logs_training_runs_training_run_id"";
                ALTER TABLE batch_losses DROP CONSTRAINT IF EXISTS ""FK_batch_losses_training_runs_training_run_id"";

                -- Drop indexes that reference training_run_id
                DROP INDEX IF EXISTS idx_checkpoints_run_epoch;
                DROP INDEX IF EXISTS idx_checkpoints_run_created;
                DROP INDEX IF EXISTS idx_checkpoints_run_best;
                DROP INDEX IF EXISTS idx_training_runs_correlation;

                -- Add uuid column to training_runs, populate from correlation_id or gen_random_uuid
                ALTER TABLE training_runs ADD COLUMN new_id uuid;
                UPDATE training_runs SET new_id = CASE
                    WHEN correlation_id IS NOT NULL AND correlation_id ~ '^[0-9a-f]{32}$'
                    THEN (substring(correlation_id,1,8) || '-' || substring(correlation_id,9,4) || '-' || substring(correlation_id,13,4) || '-' || substring(correlation_id,17,4) || '-' || substring(correlation_id,21,12))::uuid
                    ELSE gen_random_uuid()
                END;

                -- Add uuid FK column to checkpoints, map from old int
                ALTER TABLE checkpoints ADD COLUMN new_training_run_id uuid;
                UPDATE checkpoints c SET new_training_run_id = r.new_id FROM training_runs r WHERE c.training_run_id = r.id;

                -- Add uuid FK columns to logs and batch_losses (empty tables)
                ALTER TABLE training_logs ADD COLUMN new_training_run_id uuid NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000';
                ALTER TABLE batch_losses ADD COLUMN new_training_run_id uuid NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000';

                -- Drop old PK and columns
                ALTER TABLE training_runs DROP CONSTRAINT training_runs_pkey;
                ALTER TABLE training_runs DROP COLUMN id;
                ALTER TABLE training_runs DROP COLUMN IF EXISTS correlation_id;
                ALTER TABLE training_runs RENAME COLUMN new_id TO id;
                ALTER TABLE training_runs ADD PRIMARY KEY (id);

                -- Swap FK columns on checkpoints
                ALTER TABLE checkpoints DROP COLUMN training_run_id;
                ALTER TABLE checkpoints RENAME COLUMN new_training_run_id TO training_run_id;
                ALTER TABLE checkpoints ALTER COLUMN training_run_id SET NOT NULL;

                -- Swap FK columns on logs and batch_losses
                ALTER TABLE training_logs DROP COLUMN training_run_id;
                ALTER TABLE training_logs RENAME COLUMN new_training_run_id TO training_run_id;
                ALTER TABLE training_logs ALTER COLUMN training_run_id SET NOT NULL;
                ALTER TABLE batch_losses DROP COLUMN training_run_id;
                ALTER TABLE batch_losses RENAME COLUMN new_training_run_id TO training_run_id;
                ALTER TABLE batch_losses ALTER COLUMN training_run_id SET NOT NULL;

                -- Remove defaults
                ALTER TABLE training_logs ALTER COLUMN training_run_id DROP DEFAULT;
                ALTER TABLE batch_losses ALTER COLUMN training_run_id DROP DEFAULT;

                -- Recreate FKs
                ALTER TABLE checkpoints ADD CONSTRAINT ""FK_checkpoints_training_runs_training_run_id""
                    FOREIGN KEY (training_run_id) REFERENCES training_runs(id) ON DELETE CASCADE;
                ALTER TABLE training_logs ADD CONSTRAINT ""FK_training_logs_training_runs_training_run_id""
                    FOREIGN KEY (training_run_id) REFERENCES training_runs(id) ON DELETE CASCADE;
                ALTER TABLE batch_losses ADD CONSTRAINT ""FK_batch_losses_training_runs_training_run_id""
                    FOREIGN KEY (training_run_id) REFERENCES training_runs(id) ON DELETE CASCADE;

                -- Recreate indexes
                CREATE INDEX idx_checkpoints_run_epoch ON checkpoints (training_run_id, epoch);
                CREATE INDEX idx_checkpoints_run_created ON checkpoints (training_run_id, created_at);
                CREATE INDEX idx_checkpoints_run_best ON checkpoints (training_run_id, is_best) WHERE is_best = true;
                CREATE INDEX ""IX_training_logs_training_run_id_id"" ON training_logs (training_run_id, id);
                CREATE INDEX ""IX_batch_losses_training_run_id_batch"" ON batch_losses (training_run_id, batch);

                -- Drop old sequence
                DROP SEQUENCE IF EXISTS training_runs_id_seq;
            ");
        }

        protected override void Down(MigrationBuilder migrationBuilder)
        {
            throw new NotSupportedException("Cannot reverse GUID PK migration");
        }
    }
}
