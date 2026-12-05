"""Model-proposed memory candidates; persistence requires separate UI consent."""
from copy import deepcopy
import re
from pydantic import BaseModel, Field, ConfigDict
from .events import emit, to_dict
from .prompts import MEMORY_PROMPT


class MemoryDecision(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    should_save: bool
    fact: str = Field(default='', max_length=500)


def is_explicit_memory_save_request(message):
    """Detect common save requests; matching does not authorize a write."""
    return bool(re.search(
        r"(?:запам['’ʼ]?ятай|запиши\s+(?:в|у)\s+пам|remember\s+(?:that|this)|save\s+(?:this|to\s+memory))",
        str(message), re.I))


def propose_memory(client, model, user_text, events):
    """Return a candidate fact, or None, without writing to long-term memory."""
    memory_proposal = None
    # A separate LLM decision proposes whether the message may be worth retaining.
    # It is not a rule-based routing substitute and is never inferred from assistant output.
    mem_messages = [{'role':'system','content':MEMORY_PROMPT}, {'role':'user','content':user_text}]
    mem_payload = {'model':model, 'messages':mem_messages, 'format':MemoryDecision.model_json_schema(), 'stream':False, 'options':{'temperature':0}}
    emit(events, 'ollama_request', purpose='memory_decision', payload=deepcopy(mem_payload))
    try:
        mem_response = client.chat(**mem_payload)
        mem_msg = to_dict(mem_response.message)
        emit(events, 'ollama_response', purpose='memory_decision', message=mem_msg)
        if mem_msg.get('tool_calls'):
            raise ValueError('Tool calls are not allowed in memory proposals')
        decision = MemoryDecision.model_validate_json(mem_msg.get('content',''))
        emit(events, 'memory_decision', decision=decision.model_dump())
        # Reject obvious standalone questions, even if the model invents an
        # answer. This narrow guard does not prove other candidates are true.
        stripped = user_text.strip()
        explicit = is_explicit_memory_save_request(stripped)
        standalone_question = (not re.search(r'[.!?]\s+\S', stripped) and re.match(
            r'^(?:скільки|коли|де|який|яка|яке|які|чому|хто|що|чи|як|what|when|where|who|which|how|why)\b', stripped, re.I))
        standalone_request = (not re.search(r'[.!?]\s+\S', stripped)
                              and not re.search(r'\b(?:я|мене|мені|мій|моя|моє|мої|i|my|me)\b', stripped, re.I)
                              and re.match(
            r'^(?:найди|знайди|пошукай|шукай|розкажи|поясни|напиши|покажи|переклади|search|find|explain|show)\b', stripped, re.I))
        if decision.should_save and (standalone_question or standalone_request) and not explicit:
            reason = 'standalone_question' if standalone_question else 'standalone_request'
            emit(events, 'memory_proposal_blocked', reason=reason)
            return None
        if decision.should_save and decision.fact.strip():
            # A syntactically valid fact can still be invented or sensitive.
            # The UI must display and explicitly confirm it before any write.
            memory_proposal = decision.fact.strip()
            emit(events, 'memory_proposed', fact=memory_proposal)
    except Exception as e:
        emit(events, 'memory_error', stage='decision', error=f'{type(e).__name__}: {str(e)[:300]}')
    return memory_proposal
