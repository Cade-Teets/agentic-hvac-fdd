"""
call_bedrock.py
===============
Handles all communication between the agent and Claude via AWS Bedrock.

Two functions are available:

  call_claude(prompt)
      The main agent call. Claude receives the prompt along with two tools
      it can call autonomously — get_event_history and get_fleet_summary.
      Runs in a loop until Claude finishes reasoning and returns the report.
      Each tool call is executed locally and the result is sent back to Claude.

  call_claude_simple(prompt)
      A lightweight single-shot call with no tools attached.
      Used only for validation retries — when Claude needs to fix bad JSON
      or revise content without running the full tool use loop again.
"""

import boto3
from botocore.exceptions import ClientError, NoCredentialsError, ProfileNotFound
from tools import TOOL_DEFINITIONS, execute_tool


# AWS configuration
# Set AWS_PROFILE to None when running inside the Codespace or pipeline.
# Set to "cloudbank" when running locally with ~/.aws/credentials.
AWS_PROFILE    = None
AWS_REGION     = "us-west-2"
MODEL_ID       = "us.anthropic.claude-sonnet-4-6"
MAX_TOKENS     = 2000
MAX_ITERATIONS = 10  # Safety cap to prevent infinite tool use loops


def _get_client():
    # Creates a Bedrock runtime client using the active AWS credentials.
    # Supports both named profiles (local) and environment credentials (Codespace).
    try:
        if AWS_PROFILE:
            session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
        else:
            session = boto3.Session(region_name=AWS_REGION)
        return session.client("bedrock-runtime")

    except ProfileNotFound:
        raise RuntimeError(
            f"AWS profile '{AWS_PROFILE}' was not found. "
            "If you are running locally, check your .aws/credentials and .aws/config files. "
            "If you are running in the pipeline/Codespace, set AWS_PROFILE = None."
        )

    except NoCredentialsError:
        raise RuntimeError(
            "AWS credentials were not found. "
            "Run python run_pipeline.py --step login, or set up your local AWS credentials."
        )


def call_claude(prompt: str) -> str:
    """
    Main agent call — sends the diagnostic prompt to Claude with tools enabled.

    Claude receives the prompt and can autonomously call:
      - get_event_history(rtu_id): pulls all past events for the RTU
      - get_fleet_summary(): compares all RTUs in the fleet

    The loop runs until Claude finishes and returns the final report.
    If Claude calls a tool, the result is executed locally and sent back.
    Loop is capped at MAX_ITERATIONS to prevent runaway calls.
    """
    client   = _get_client()
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    iteration = 0

    while iteration < MAX_ITERATIONS:
        iteration += 1
        print(f"   [AGENT] Reasoning step {iteration}/{MAX_ITERATIONS}...")

        try:
            response = client.converse(
                modelId=MODEL_ID,
                messages=messages,
                toolConfig={"tools": TOOL_DEFINITIONS},
                inferenceConfig={
                    "maxTokens": MAX_TOKENS,
                    "temperature": 0.1,
                }
            )

        except ClientError as error:
            raise RuntimeError(
                f"Bedrock call failed.\n"
                f"Profile: {AWS_PROFILE if AWS_PROFILE else 'default/environment credentials'}\n"
                f"Region: {AWS_REGION}\n"
                f"Model ID: {MODEL_ID}\n"
                f"Error: {error}"
            )

        stop_reason    = response.get("stopReason", "")
        output_message = response["output"]["message"]
        content_blocks = output_message.get("content", [])

        # Add Claude's response to the message history so the conversation continues
        messages.append({"role": "assistant", "content": content_blocks})

        # Claude finished reasoning — extract and return the final text
        if stop_reason == "end_turn":
            for block in content_blocks:
                if "text" in block:
                    return block["text"]
            return ""

        # Claude wants to call a tool — execute it and send the result back
        if stop_reason == "tool_use":
            tool_results = []

            for block in content_blocks:
                if "toolUse" in block:
                    tool_name   = block["toolUse"]["name"]
                    tool_input  = block["toolUse"]["input"]
                    tool_use_id = block["toolUse"]["toolUseId"]

                    print(f"  [TOOL] Calling: {tool_name}")
                    result = execute_tool(tool_name, tool_input)
                    print(f"  [TOOL] Returned {len(result)} characters of context")

                    tool_results.append({
                        "toolResult": {
                            "toolUseId": tool_use_id,
                            "content": [{"text": result}]
                        }
                    })

            # Send all tool results back to Claude in one message
            if tool_results:
                messages.append({"role": "user", "content": tool_results})

            continue

        # Unexpected stop reason — log and exit the loop safely
        print(f"  [AGENT] Unexpected stop reason: {stop_reason}. Stopping loop.")
        break

    raise RuntimeError(
        f"Agent loop ended without a final response after {iteration} iterations."
    )


def call_claude_simple(prompt: str) -> str:
    """
    Lightweight single-shot call to Claude with no tools attached.

    Used only during validation retries — when the agent needs Claude to fix
    a JSON structure error or revise content that failed the validation gates.
    Running the full tool use loop for a revision is unnecessary and can cause
    Claude to return an empty response instead of the corrected JSON.
    """
    client   = _get_client()
    messages = [{"role": "user", "content": [{"text": prompt}]}]

    try:
        response = client.converse(
            modelId=MODEL_ID,
            messages=messages,
            inferenceConfig={
                "maxTokens": MAX_TOKENS,
                "temperature": 0.1,
            }
        )
        for block in response["output"]["message"]["content"]:
            if "text" in block:
                return block["text"]
        return ""

    except ClientError as error:
        raise RuntimeError(
            f"Bedrock call failed.\n"
            f"Region: {AWS_REGION}\n"
            f"Model ID: {MODEL_ID}\n"
            f"Error: {error}"
        )