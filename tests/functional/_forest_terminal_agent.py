"""Fixed real-model call topology for the Forest terminal/cap nightly."""

from typing import Any
from uuid import uuid4

from nemo_gym.agents import BaseResponsesAPIAgentConfig, SimpleResponsesAPIAgent
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class ForestAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef


class ForestRunRequest(BaseRunRequest):
    expected_answer: str


class ForestVerifyResponse(BaseVerifyResponse):
    probe_discarded_response_id: str
    probe_first_response_id: str
    probe_scored_response_id: str


class ForestTerminalAgent(SimpleResponsesAPIAgent):
    config: ForestAgentConfig

    async def responses(
        self, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> NeMoGymResponse:
        raise NotImplementedError("The Forest nightly uses /run")

    async def run(self, body: ForestRunRequest) -> ForestVerifyResponse:
        async def generate(inputs: list[dict[str, Any]]) -> dict[str, Any]:
            response = await self.server_client.post(
                server_name=self.config.model_server.name,
                url_path=self.url_path_for_run("/v1/responses", body),
                json={"input": inputs},
            )
            await raise_for_status(response)
            return await get_response_json(response)

        discarded = await generate(
            [{"role": "user", "content": "Name one color. Answer in one word."}]
        )
        inputs = body.responses_create_params.model_dump()["input"]
        assert isinstance(inputs, list) and inputs
        first = await generate(inputs)
        scored = await generate(
            inputs
            + first["output"]
            + [{"role": "user", "content": "Give the final numeric answer only."}]
        )
        text = "".join(
            part["text"]
            for item in scored["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        )
        unmatched = {**scored, "id": f"unmatched-{uuid4()}", "output": []}
        return ForestVerifyResponse(
            responses_create_params=body.responses_create_params,
            response=NeMoGymResponse.model_validate(unmatched),
            reward=float(text.strip() == body.expected_answer),
            probe_discarded_response_id=discarded["id"],
            probe_first_response_id=first["id"],
            probe_scored_response_id=scored["id"],
        )


if __name__ == "__main__":
    ForestTerminalAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ForestTerminalAgent.run_webserver()
