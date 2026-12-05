"""Model-proposed memory candidates; persistence requires separate UI consent."""
from copy import deepcopy
from pydantic import BaseModel, Field, ConfigDict
from .events import emit, to_dict
from .prompts import MEMORY_PROMPT


class MemoryDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    should_save: bool
    fact: str = Field(default='', max_length=500)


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
        decision = MemoryDecision.model_validate_json(mem_msg.get('content',''))
        emit(events, 'memory_decision', decision=decision.model_dump())
        if decision.should_save and decision.fact.strip():
            # A syntactically valid fact can still be invented or sensitive.
            # The UI must display and explicitly confirm it before any write.
            memory_proposal = decision.fact.strip()
            emit(events, 'memory_proposed', fact=memory_proposal)
    except Exception as e:
        emit(events, 'memory_error', stage='decision', error=f'{type(e).__name__}: {str(e)[:300]}')
    return memory_proposal
