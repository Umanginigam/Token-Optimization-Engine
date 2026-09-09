from harness.pipeline import Pipeline, identity_transform


class FakeClient:

    name = "fake"

    def __init__(self):
        self.calls = []

    def generate(self, prompt, meta=None):
        self.calls.append({
            "prompt": prompt,
            "meta": meta,
        })

        class Result:
            text = "Paris"
            prompt_tokens = 20
            completion_tokens = 1
            total_tokens = 21
            cost = 0.001
            info = {}

        return Result()


def example():
    return {
        "question": "What city is the Eiffel Tower in?",
        "context": "The Eiffel Tower is located in Paris.",
    }


class TestIdentityTransform:

    def test_returns_context_unchanged(self):
        context = "Some context."
        assert identity_transform("Question?", context) == context


class TestPipeline:

    def test_runs_client(self):
        client = FakeClient()
        pipeline = Pipeline(client)

        result = pipeline.run_one(example())

        assert result["prediction"] == "Paris"
        assert result["prompt_tokens"] == 20
        assert result["completion_tokens"] == 1
        assert result["total_tokens"] == 21
        assert result["cost"] == 0.001

    def test_prompt_contains_question_and_context(self):
        client = FakeClient()
        pipeline = Pipeline(client)

        pipeline.run_one(example())

        prompt = client.calls[0]["prompt"]

        assert "What city is the Eiffel Tower in?" in prompt
        assert "The Eiffel Tower is located in Paris." in prompt

    def test_transform_changes_context(self):
        client = FakeClient()

        def transform(question, context):
            return "Paris only."

        pipeline = Pipeline(client, transform)
        pipeline.run_one(example())

        prompt = client.calls[0]["prompt"]

        assert "Paris only." in prompt
        assert "The Eiffel Tower is located in Paris." not in prompt

    def test_metadata_contains_question_and_context(self):
        client = FakeClient()
        pipeline = Pipeline(client)

        pipeline.run_one(example())

        meta = client.calls[0]["meta"]

        assert meta["question"] == example()["question"]
        assert meta["context"] == example()["context"]