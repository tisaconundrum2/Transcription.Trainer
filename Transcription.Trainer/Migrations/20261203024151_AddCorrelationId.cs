using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class AddCorrelationId : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<string>(
                name: "correlation_id",
                table: "training_runs",
                type: "text",
                nullable: true);

            migrationBuilder.CreateIndex(
                name: "idx_training_runs_correlation",
                table: "training_runs",
                column: "correlation_id",
                unique: true,
                filter: "correlation_id IS NOT NULL");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "idx_training_runs_correlation",
                table: "training_runs");

            migrationBuilder.DropColumn(
                name: "correlation_id",
                table: "training_runs");
        }
    }
}
