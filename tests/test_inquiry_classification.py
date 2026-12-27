import asyncio
import io
import json

import pytest
from fastapi.testclient import TestClient

from src.llm import classify as C
from src.server import app as A
from src.server.session import Session


@pytest.mark.parametrize('category,key,recommend', [
    ('S1', 'S1', '공통-1'), ('S3', 'S3', 'S3-2'), ('S5', 'S5', '공통-1'),
    ('transfer', None, '공통-3'), ('mistake', None, 'connect'),
    ('unknown', None, None),
])
def test_model_request_and_categories(monkeypatch, category, key, recommend):
    def respond(request, timeout):
        body = json.loads(request.data)
        assert body['model'] == 'qwen2.5:3b'
        assert body['stream'] is False
        assert json.loads(body['messages'][1]['content']) == ['카드', '분실']
        assert timeout == A.CLASSIFY_TIMEOUT
        return io.BytesIO(json.dumps({'message': {'content': json.dumps(
            {'category': category})}}).encode())
    monkeypatch.setattr(C.urllib.request, 'urlopen', respond)
    result = A.classify_inquiry(['카드', '분실'])
    assert (result['key'], result['recommend']) == (key, recommend)
    assert result['source'] == 'ollama'


@pytest.mark.parametrize('words', [[], [None], ['카드', None], [' ']])
def test_incomplete_words_do_not_call_model(monkeypatch, words):
    def unexpected(*args, **kwargs):
        pytest.fail('Incomplete words must not reach Ollama')
    monkeypatch.setattr(C.urllib.request, 'urlopen', unexpected)
    assert A.classify_inquiry(words)['status'] == 'incomplete'


@pytest.mark.parametrize('content', ['not json', '{"category":"S99"}',
                                     '{"category":[]}', '{}'])
def test_invalid_output_falls_back(monkeypatch, content):
    monkeypatch.setattr(C.urllib.request, 'urlopen', lambda *a, **kw:
                        io.BytesIO(json.dumps({'message': {'content': content}}).encode()))
    result = asyncio.run(A.classify_safely(['카드']))
    assert result['status'] == 'error'
    assert result['key'] is None


@pytest.mark.parametrize('error', [OSError('offline'), TimeoutError('timeout')])
def test_connection_failure(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(C.urllib.request, 'urlopen', fail)
    assert asyncio.run(A.classify_safely(['카드']))['status'] == 'error'


@pytest.mark.parametrize('summary_fails', [False, True])
def test_send_delivers_classification_to_both_panels(monkeypatch, summary_fails):
    session = Session()
    session.add_word({'status': 'confirmed', 'word': '카드', 'candidates': []})
    session.done()
    room = A.Room(A.DEFAULT_ROOM)  # 상담방 하나에 이 상담을 넣고 보낸다
    room.session = session
    monkeypatch.setattr(A, 'rooms', {A.DEFAULT_ROOM: room})
    classification = {'key': 'S1', 'recommend': '공통-1', 'status': 'ok'}
    monkeypatch.setattr(A, 'classify_inquiry', lambda words: classification)
    def summarize(words):
        if summary_fails:
            raise OSError('summary unavailable')
        return {'guard': 'pass', 'sentence': '카드', 'source': 'template'}
    monkeypatch.setattr(A, 'summarize', summarize)
    messages = []
    async def collect(r, role, message):
        messages.append((role, message))
    monkeypatch.setattr(A, 'send_to', collect)
    asyncio.run(A.handle(room, 'customer', {'type': 'send'}))
    for role, kind in [('staff', 'summary'), ('customer', 'sent')]:
        message = next(m for r, m in messages if r == role and m['type'] == kind)
        assert message['classification'] == classification
        assert message['guard'] == ('error' if summary_fails else 'pass')
    assert session.sending is False


def test_existing_ui_is_served():
    client = TestClient(A.app)
    for path in ['/ui', '/index.html']:
        response = client.get(path)
        assert response.status_code == 200
        assert 'applyServerClassification' in response.text
