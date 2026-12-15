from app.analysis import MISSING, PARTIAL, STRONG, RequirementList, check_gaps, extract_requirements
from app.llm import LLM, ask, ask_validated
from conftest import FakeLLM


def status(gaps, name):
    return next(g.status for g in gaps if g.requirement == name)


def test_fallback_extracts_known_skills(jd_text):
    names = [r.name for r in extract_requirements(jd_text, LLM())]
    for expected in ("Python", "FastAPI", "RAG", "Docker", "AWS", "Kubernetes", "CI/CD", "PostgreSQL"):
        assert expected in names


def test_gap_statuses_on_sample(jd_text, index):
    gaps = check_gaps(extract_requirements(jd_text, LLM()), index)
    assert status(gaps, "FastAPI") == STRONG        # used in the DocuAsk project
    assert status(gaps, "Docker") == STRONG
    assert status(gaps, "AWS") == MISSING
    assert status(gaps, "Kubernetes") == MISSING


def test_skill_only_in_skills_list_is_partial(index):
    # 'Linux' is only listed under SKILLS, never shown in a job or project line.
    from app.analysis import Requirement
    gaps = check_gaps([Requirement(name="Linux")], index)
    assert gaps[0].status == PARTIAL


def test_responsibilities_are_not_scored_and_not_called_failures(index):
    from app.analysis import Requirement, is_scored
    gaps = check_gaps([Requirement(name="Writing documentation", category="responsibility"),
                       Requirement(name="Kubernetes", category="tool")], index)
    docs, k8s = gaps
    assert not is_scored(docs) and is_scored(k8s)
    assert "Prepare" in docs.reason


def test_responsibility_questions_ask_for_a_story_not_for_learning_plans(index):
    from app.analysis import Requirement
    from app.interview import make_questions
    gaps = check_gaps([Requirement(name="Technical design decisions", category="responsibility"),
                       Requirement(name="Kubernetes", category="tool")], index)
    texts = {q.requirement: q.text for q in make_questions(gaps)}
    story = texts["Technical design decisions"]
    assert "first month" not in story                      # never the "how would you learn it" question
    assert "time you did this" in story or "real example" in story
    assert "first month" in texts["Kubernetes"]             # tools still get the learning-plan question


def test_ways_of_working_are_always_responsibilities_whatever_the_model_says(jd_text):
    reply = ('{"requirements":[{"name":"Remote Agile Team experience","category":"skill"},'
             '{"name":"Written and verbal communication","category":"tool"},'
             '{"name":"Terraform","category":"tool"}]}')
    cats = {r.name: r.category for r in extract_requirements(jd_text, FakeLLM(reply))}
    assert cats["Remote Agile Team experience"] == "responsibility"
    assert cats["Written and verbal communication"] == "responsibility"
    assert cats["Terraform"] == "tool"


def test_sdlc_is_a_process_not_a_scored_skill():
    reply = '{"requirements":[{"name":"Software Development Life Cycle","category":"skill"},{"name":"SDLC automation","category":"skill"}]}'
    cats = {r.category for r in extract_requirements("jd text " * 5, FakeLLM(reply))}
    assert cats == {"responsibility"}


def test_fallback_treats_agile_as_a_responsibility():
    cats = {r.name: r.category for r in extract_requirements("We use Agile and Python daily.", LLM())}
    assert cats == {"Python": "skill", "Agile": "responsibility"}


def _resp(name):
    from app.analysis import Requirement
    return Requirement(name=name, category="responsibility")


def _reply(name, level, ids, reason="x"):
    import json
    return json.dumps({"items": [{"name": name, "level": level, "chunk_ids": ids, "reason": reason}]})


def test_ai_assessment_cites_real_cv_lines(index):
    cited = index.chunks[3].id
    llm = FakeLLM(_reply("Writing automated tests", "strong", [cited], "Tests are mentioned."))
    gap = check_gaps([_resp("Writing automated tests")], index, llm)[0]
    assert gap.status == STRONG and gap.assessed_by == "ai" and gap.evidence == [cited]


def test_ai_sees_the_whole_cv_so_a_search_miss_cannot_hide_a_line(index):
    llm = FakeLLM(_reply("Anything at all", "none", []))
    check_gaps([_resp("Anything at all")], index, llm)
    prompt = llm.prompts[0]
    assert all(f"[{c.id}]" in prompt for c in index.chunks)


def test_ai_assessment_citing_an_invented_line_is_ignored(index):
    llm = FakeLLM(_reply("Managing a data centre", "strong", ["C999"], "trust me"))
    gap = check_gaps([_resp("Managing a data centre")], index, llm)[0]
    assert gap.assessed_by == "rules"        # fell back to the similarity check
    assert gap.status != STRONG


def test_ai_can_say_nothing_matches(index):
    llm = FakeLLM(_reply("Writing automated tests", "none", []))
    gap = check_gaps([_resp("Writing automated tests")], index, llm)[0]
    assert gap.status == MISSING and gap.assessed_by == "ai"


def test_one_call_judges_every_responsibility(index):
    import json
    reply = json.dumps({"items": [
        {"name": "Code reviews", "level": "none", "chunk_ids": [], "reason": ""},
        {"name": "Writing tests", "level": "partial", "chunk_ids": [index.chunks[0].id], "reason": "indirect"}]})
    llm = FakeLLM(reply)
    gaps = check_gaps([_resp("Code reviews"), _resp("Writing tests")], index, llm)
    assert len(llm.prompts) == 1
    assert [g.status for g in gaps] == [MISSING, PARTIAL]


def test_answers_about_unrequested_names_are_ignored(index):
    llm = FakeLLM(_reply("Something I invented", "strong", [index.chunks[0].id]))
    gap = check_gaps([_resp("Writing tests")], index, llm)[0]
    assert gap.assessed_by == "rules"


def test_ai_is_not_used_for_scored_skills(index):
    from app.analysis import Requirement
    llm = FakeLLM('{"level":"strong","chunk_ids":["C1"],"reason":"x"}')
    gaps = check_gaps([Requirement(name="Kubernetes", category="tool")], index, llm)
    assert gaps[0].status == MISSING and llm.prompts == []   # exact rules decide skills; no model call


def test_vague_requirements_are_dropped():
    reply = '{"requirements":[{"name":"Software development"},{"name":"Writing code"},{"name":"Terraform"}]}'
    assert [r.name for r in extract_requirements("jd text " * 5, FakeLLM(reply))] == ["Terraform"]


def test_llm_requirements_are_validated_and_deduplicated(jd_text):
    reply = '{"requirements":[{"name":"Python"},{"name":"python"},{"name":"' + "x" * 80 + '"},{"name":"RAG"}]}'
    names = [r.name for r in extract_requirements(jd_text, FakeLLM(reply))]
    assert names == ["Python", "RAG"]


def test_bad_llm_json_falls_back_to_vocabulary(jd_text):
    names = [r.name for r in extract_requirements(jd_text, FakeLLM("sorry, I cannot"))]
    assert "Python" in names


def test_prompts_are_redacted_before_reaching_the_model():
    llm = FakeLLM("{}")
    ask(llm, "Contact asha.rao@example.com or +91 90000 00000 about the role")
    sent = llm.prompts[0]
    assert "@" not in sent and "90000" not in sent


def test_invalid_schema_is_rejected():
    assert ask_validated(FakeLLM('{"wrong": 1}'), "x", RequirementList) is None
