using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class AddDatasetIndex : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateIndex(
                name: "idx_samples_dataset",
                table: "samples",
                column: "dataset");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "idx_samples_dataset",
                table: "samples");
        }
    }
}
