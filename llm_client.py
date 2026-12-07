"""Reliable client for the supplied offline mock LLM, with optional live endpoint mode."""
import os, time
import mock_llm
BASE_DELAY=0.05

class LLMError(RuntimeError):
    """Raised when the completion endpoint returns a non-retryable error."""

def call_llm(messages, temperature=0.0, max_tokens=300, include_auth=True, url=None):
    """Call the configured chat endpoint, retrying HTTP 429 up to three times."""
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    live=os.getenv('LLM_MODE','mock').lower()=='live'
    if live:
        import requests
        endpoint=os.getenv('LLM_URL','https://openrouter.ai/api/v1/chat/completions')
        key=os.getenv('LLM_API_KEY','')
        headers={'Content-Type':'application/json','Authorization':f'Bearer {key}'}
        post=lambda: requests.post(endpoint,headers=headers,json=payload,timeout=30)
    else:
        endpoint=url or mock_llm.URL
        headers={'Content-Type':'application/json'}
        if include_auth: headers['Authorization']='Bearer offline-mock-token'
        post=lambda: mock_llm.post(endpoint,headers=headers,json=payload)
    for attempt in range(4):
        response=post()
        if response.status_code==200:
            body=response.json(); choice=body['choices'][0]
            if choice.get('finish_reason')=='length': print('Warning: response truncated (finish_reason=length)')
            return choice['message']['content']
        if response.status_code==429 and attempt<3:
            time.sleep(BASE_DELAY*(2**attempt)); continue
        raise LLMError(f'LLM request failed with HTTP {response.status_code}: {getattr(response,"text","")}')
    raise LLMError('LLM request failed after three retries')
