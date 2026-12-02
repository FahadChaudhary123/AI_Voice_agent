"""Fine-tune a Gemini model on Vertex AI using the dataset the agent exported.

The Gemini Developer API (API keys) does not offer tuning; Vertex AI does.

Prerequisites:
  1. A Google Cloud project with Vertex AI enabled and billing on.
  2. `gcloud auth application-default login`
  3. A Cloud Storage bucket. Upload the dataset:
       gcloud storage cp data/finetune_dataset.jsonl gs://YOUR_BUCKET/finetune_dataset.jsonl
  4. Run:
       python tune_vertex.py --project YOUR_PROJECT --bucket-uri gs://YOUR_BUCKET/finetune_dataset.jsonl

When the job finishes it prints the tuned model endpoint. Calling a tuned model
also needs Vertex AI. See README "Real fine-tuning".
"""
import argparse
import time

from google import genai
from google.genai import types


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--location", default="us-central1")
    p.add_argument("--bucket-uri", required=True, help="gs:// path to finetune_dataset.jsonl")
    p.add_argument("--base-model", default="gemini-2.5-flash")
    p.add_argument("--name", default="voice-agent-tuned")
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()

    client = genai.Client(vertexai=True, project=args.project, location=args.location)
    job = client.tunings.tune(
        base_model=args.base_model,
        training_dataset=types.TuningDataset(gcs_uri=args.bucket_uri),
        config=types.CreateTuningJobConfig(tuned_model_display_name=args.name,
                                           epoch_count=args.epochs),
    )
    print(f"Started tuning job: {job.name}")
    while job.state not in (types.JobState.JOB_STATE_SUCCEEDED,
                            types.JobState.JOB_STATE_FAILED,
                            types.JobState.JOB_STATE_CANCELLED):
        time.sleep(60)
        job = client.tunings.get(name=job.name)
        print(f"  state: {job.state}")

    if job.state == types.JobState.JOB_STATE_SUCCEEDED:
        print(f"Done. Tuned model endpoint: {job.tuned_model.endpoint}")
    else:
        print(f"Tuning ended with state {job.state}: {job.error}")


if __name__ == "__main__":
    main()
