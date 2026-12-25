"""The review agent's transcript repair and voice references (review_agent_lines.py; docs/review-agent.md, *Transcript and
voices*): retime, split, merge and rewrite of automatic lines, the person's lines left whole, the spoken-language check,
the transcript report, the voice-reference report and its add/remove, and undo of all of them."""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import db, media, review_agent, review_agent_cuts, review_agent_lines as lines
from app.main import app

MAI, SAKUTA, CARD = 'ch-mai', 'ch-sakuta', 'ch-card'


def current():
    return db.all_rows("""SELECT id,start_time,end_time,text,character_context_id,speaker_source,origin,words_json,evidence_json
        FROM transcript_segments WHERE superseded_by IS NULL AND deleted=0 ORDER BY start_time""")


class ScriptTest(unittest.TestCase):
    def test_language_of_a_line(self):
        self.assertEqual(lines.language_of(lines.script_counts('柚子ちゃんといい子にするから')), 'Japanese')
        self.assertEqual(lines.language_of(lines.script_counts("Yuzu, you're too small.")), 'Latin')
        self.assertEqual(lines.language_of(lines.script_counts('안녕하세요')), 'Korean')

    def test_foreign_lines_in_a_japanese_episode(self):
        self.assertTrue(lines.foreign("Don't cry, come here.", 'Japanese'))
        self.assertTrue(lines.foreign('Sasa, sasa no kami', 'Japanese'))  # romaji: the script cannot tell it from English
        self.assertFalse(lines.foreign('柚子', 'Japanese'))                 # all kanji is still Japanese
        self.assertFalse(lines.foreign('OK', 'Japanese') and False)
        self.assertFalse(lines.foreign('はい', 'Japanese'))
        self.assertFalse(lines.foreign('Hello', None))

    def test_flags(self):
        line = {'start_time': 0, 'end_time': 12, 'text': "Yuzu, I always eat it all. I leave some."}
        self.assertEqual(lines.flags(line, 'Japanese'), ['not_in_spoken_language', 'long'])
        self.assertEqual(lines.flags({'start_time': 0, 'end_time': 0.2, 'text': 'あ'}, 'Japanese'), ['fragment'])

    def test_by_person(self):
        self.assertFalse(lines.by_person({'origin': 'model', 'speaker_source': 'voice'}))
        self.assertFalse(lines.by_person({'origin': 'model', 'speaker_source': 'agent'}))
        for origin in ('manual_edit', 'manual', 'srt_edit', 'assistant_edit'):
            self.assertTrue(lines.by_person({'origin': origin, 'speaker_source': None}))
        self.assertTrue(lines.by_person({'origin': 'model', 'speaker_source': 'manual'}))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (db.DATA_DIR, db.DB_PATH, media.DATA_DIR)
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = db.DATA_DIR / 'app.sqlite3'
        db.init_db()
        with db.connect() as conn:
            conn.execute("INSERT INTO projects(id,title) VALUES ('p','P')")
            conn.execute("""INSERT INTO episodes(id,project_id,title,original_filename,original_ext,status,settings_json,duration,has_audio)
                VALUES ('e','p','Episode','a.mp4','.mp4','ready','{}',60,1)""")
            for character, title in ((MAI, 'Mai'), (SAKUTA, 'Sakuta')):
                conn.execute("INSERT INTO context_items(id,project_id,kind,title,content) VALUES (?,?,'character',?,'')", (character, 'p', title))
            conn.execute("INSERT INTO context_items(id,project_id,kind,title,content,unregistered) VALUES (?,?,'character','Unregistered 1','',1)", (CARD, 'p'))
            for index in range(3):
                conn.execute('INSERT INTO cuts(id,episode_id,cut_index,start_time,end_time) VALUES (?,?,?,?,?)',
                             (f'c{index + 1}', 'e', index, index * 20.0, index * 20.0 + 20))
            rows = [  # cut 1 (0-20 s)
                ('t1', 1.0, 3.0, 'おはよう', MAI, 'voice', 'model', json.dumps([[1.0, 1.6, 'おは'], [1.6, 3.0, 'よう']])),
                ('t2', 4.0, 16.0, "Yuzu, I always eat it all. I leave some. That's why, Mom hates Yuzu.", None, None, 'model', None),
                ('t3', 16.5, 17.0, 'ね', None, None, 'model', None),
                ('t4', 17.2, 18.4, 'そうだね', None, None, 'model', None),
                ('t5', 18.6, 19.6, 'ありがとう', SAKUTA, 'manual', 'manual_edit', None),   # the person's
                # cut 2 (20-40 s)
                ('t6', 21.0, 25.0, 'いつも一緒だよ', MAI, 'manual', 'model', None),
                ('t7', 26.0, 30.0, 'また明日', SAKUTA, 'agent', 'model', None),
                ('t8', 31.0, 34.0, '行ってきます', SAKUTA, 'voice', 'model', None),
            ]
            for row in rows:
                conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,character_context_id,speaker_source,origin,words_json,speaker_label)
                    VALUES (?,?,?,?,?,?,?,?,?,'SPEAKER_01')""", (row[0], 'e', *row[1:]))
        self.client = TestClient(app)
        self.run = self.client.post('/api/episodes/e/review-agent/runs', json={'model': 'test'}).json()['id']

    def tearDown(self):
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def act(self, actions, cut='c1', **extra):
        return self.client.post(f'/api/cuts/{cut}/review-agent/voices', json={'actions': actions, 'run_id': self.run, **extra}).json()

    def undo_run(self):
        return self.client.post(f'/api/agent-runs/{self.run}/undo').json()


class PacketTest(Base):
    def test_spoken_language_flags_and_the_persons_lines(self):
        packet = self.client.get('/api/cuts/c1/review-agent/voices').json()
        self.assertEqual(packet['spoken_language'], 'Japanese')
        by_line = {item['line']: item for item in packet['lines']}
        self.assertEqual(by_line['L2']['flags'], ['not_in_spoken_language', 'long'])
        self.assertIn('fragment', by_line['L3']['flags'])
        self.assertTrue(by_line['L5']['set_by_person'])
        self.assertNotIn('flags', by_line['L5'])
        self.assertNotIn('L5', packet['open'])
        self.assertEqual(packet['to_check'], ['L2', 'L3'])

    def test_transcript_report(self):
        report = self.client.get('/api/episodes/e/review-agent/transcript').json()
        self.assertEqual(report['spoken_language']['language'], 'Japanese')
        self.assertEqual(report['person_lines_left_alone'], 2)  # t5 (edited) and t6 (speaker set)
        self.assertEqual([row['cut'] for row in report['cuts']], [1])
        self.assertEqual(report['flag_counts']['not_in_spoken_language'], 1)

    def test_cut_table_filters(self):
        with db.connect() as conn:
            rows = review_agent_cuts.table(conn, 'e')['cuts']
        first = rows[0]
        self.assertEqual(first['lines_to_fix']['not_in_spoken_language'], 1)
        self.assertTrue(review_agent_cuts.FILTERS['foreign_lines'][1](first))
        self.assertFalse(review_agent_cuts.FILTERS['lines_to_fix'][1](rows[1]))

    def test_open_lines_leave_the_persons_out(self):
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET character_context_id=NULL,speaker_source=NULL WHERE id='t5'")
            ids = {line['id'] for line in review_agent._open_lines(conn, 'e', 0, 20)}
        self.assertEqual(ids, {'t2', 't3', 't4'})


class EditTest(Base):
    def test_rewrite_needs_the_spoken_language(self):
        answer = self.act([{'do': 'rewrite', 'line': 'L2', 'text': 'Yuzu always leaves some.'}])
        self.assertIn('not written in Japanese', answer['refused'][0]['reason'])
        answer = self.act([{'do': 'rewrite', 'line': 'L2', 'text': 'でも柚子いつも食べきれなくて残しちゃうから', 'heard_by': 'whisper', 'why': 'heard'}])
        self.assertEqual(answer['refused'], [])
        row = [r for r in current() if r['start_time'] == 4.0][0]
        self.assertEqual((row['text'], row['origin']), ('でも柚子いつも食べきれなくて残しちゃうから', 'model'))
        evidence = json.loads(row['evidence_json'])['reviewer']
        self.assertEqual((evidence['heard_by'], evidence['rewrote_from'][:4]), ('whisper', 'Yuzu'))
        self.assertEqual(self.undo_run()['conflicts'], [])
        self.assertTrue([r for r in current() if r['start_time'] == 4.0][0]['text'].startswith('Yuzu'))

    def test_rewrite_in_another_language_when_spoken_so(self):
        answer = self.act([{'do': 'rewrite', 'line': 'L3', 'text': 'Sunny side up', 'spoken_in_other_language': True}])
        self.assertEqual(answer['refused'], [])

    def test_split_keeps_words_and_gives_speakers(self):
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET text='でも柚子いつも。だからママ柚子のこと嫌い。柚子いい子にする' WHERE id='t2'")
        answer = self.act([{'do': 'split', 'line': 'L2', 'at': [6.4, 11.6], 'texts': ['でも柚子いつも。', 'だからママ柚子のこと嫌い。', '柚子いい子にする'],
                            'speakers': ['Mai', None, 'Sakuta']}])
        self.assertEqual(answer['refused'], [])
        pieces = [r for r in current() if 4.0 <= r['start_time'] < 16.0]
        self.assertEqual([(r['start_time'], r['end_time']) for r in pieces], [(4.0, 6.4), (6.4, 11.6), (11.6, 16.0)])
        self.assertEqual([r['character_context_id'] for r in pieces], [MAI, None, SAKUTA])
        self.assertEqual({r['origin'] for r in pieces}, {'model'})
        self.assertEqual(pieces[0]['speaker_source'], 'agent')
        self.assertEqual(self.undo_run()['conflicts'], [])
        restored = [r for r in current() if 4.0 <= r['start_time'] < 16.0]
        self.assertEqual([(r['start_time'], r['end_time'], r['character_context_id']) for r in restored], [(4.0, 16.0, None)])

    def test_split_of_a_guessed_speaker_leaves_unnamed_pieces_open(self):
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET text='でも柚子いつも。だからママ柚子のこと嫌い。', character_context_id=?, "
                         "speaker_source='qwen' WHERE id='t2'", (MAI,))
        answer = self.act([{'do': 'split', 'line': 'L2', 'at': [6.4], 'texts': ['でも柚子いつも。', 'だからママ柚子のこと嫌い。'],
                            'speakers': [None, 'Sakuta']}])
        self.assertEqual(answer['refused'], [])
        pieces = [r for r in current() if 4.0 <= r['start_time'] < 16.0]
        self.assertEqual([(r['character_context_id'], r['speaker_source']) for r in pieces], [(None, None), (SAKUTA, 'agent')])

    def test_split_that_changes_words_needs_rewritten_and_the_language(self):
        texts = ['でも柚子いつも食べきれなくて', 'だからママ柚子のこと嫌いになっちゃったんだ']
        answer = self.act([{'do': 'split', 'line': 'L2', 'at': 10, 'texts': texts}])
        self.assertIn('rewritten', answer['refused'][0]['reason'])
        answer = self.act([{'do': 'split', 'line': 'L2', 'at': 10, 'texts': ['But Yuzu', texts[1]], 'rewritten': True}])
        self.assertIn('not written in Japanese', answer['refused'][0]['reason'])
        answer = self.act([{'do': 'split', 'line': 'L2', 'at': 10, 'texts': texts, 'rewritten': True}])
        self.assertEqual(answer['refused'], [])

    def test_remove_deletes_automatic_lines_and_undo_brings_them_back(self):
        answer = self.act([{'do': 'remove', 'lines': ['L2', 'L3'], 'why': 'short'}])
        self.assertIn('what you heard', answer['refused'][0]['reason'])
        before = {r['id'] for r in current()}
        texts = sorted(r['text'] for r in current())
        answer = self.act([{'do': 'delete', 'lines': ['L2', 'L3'], 'why': 'vocal activity 0% under them, Whisper heard nothing'}])
        self.assertEqual(answer['refused'], [])
        left = {r['id'] for r in current()}
        self.assertEqual(len(before - left), 2)
        with db.connect() as conn:
            tombstones = conn.execute("SELECT origin, evidence_json FROM transcript_segments WHERE deleted=1 AND superseded_by IS NULL").fetchall()
        self.assertEqual(len(tombstones), 2)
        self.assertEqual({row['origin'] for row in tombstones}, {'model'})
        self.assertTrue(json.loads(tombstones[0]['evidence_json'])['reviewer']['removed'])
        self.assertEqual(self.undo_run()['conflicts'], [])
        back = current()
        self.assertEqual(len(back), len(before))
        self.assertEqual(sorted(r['text'] for r in back), texts)

    def test_remove_never_touches_the_persons_lines(self):
        answer = self.act([{'do': 'remove', 'lines': ['L5'], 'why': 'vocal activity 0% under it, nothing heard'}])
        self.assertIn('The person fixed', answer['refused'][0]['reason'])

    def test_split_points_inside_the_line(self):
        answer = self.act([{'do': 'split', 'line': 'L2', 'at': [17], 'texts': ['a', 'b']}])
        self.assertIn('inside the line', answer['refused'][0]['reason'])

    def test_retime_clears_words_and_refuses_covering_another_line(self):
        answer = self.act([{'do': 'retime', 'line': 'L1', 'from': 0.8, 'to': 3.3}])
        self.assertEqual(answer['refused'], [])
        row = current()[0]
        self.assertEqual((row['start_time'], row['end_time'], row['words_json']), (0.8, 3.3, None))
        answer = self.act([{'do': 'retime', 'line': 'L3', 'from': 16.5, 'to': 18.5}])
        self.assertIn('another line', answer['refused'][0]['reason'])
        answer = self.act([{'do': 'retime', 'line': 'L3', 'from': 9.0, 'to': 9.4}])
        self.assertIn('more than', answer['refused'][0]['reason'])
        self.assertEqual(self.undo_run()['conflicts'], [])
        row = current()[0]
        self.assertEqual((row['start_time'], row['end_time']), (1.0, 3.0))
        self.assertIsNotNone(row['words_json'])

    def test_merge_neighbours(self):
        answer = self.act([{'do': 'merge', 'lines': ['L3', 'L4'], 'character': 'Mai'}])
        self.assertEqual(answer['refused'], [])
        merged = [r for r in current() if r['start_time'] == 16.5][0]
        self.assertEqual((merged['text'], merged['end_time'], merged['character_context_id'], merged['origin']), ('ねそうだね', 18.4, MAI, 'model'))
        self.assertEqual(merged['speaker_source'], 'agent')
        self.assertEqual(self.undo_run()['conflicts'], [])
        self.assertEqual([r['text'] for r in current() if 16 < r['start_time'] < 18.5], ['ね', 'そうだね'])

    def test_merge_of_lines_with_two_diarization_labels(self):
        # Ep 6 cut 236: the merge answered 500 (speaker_label NOT NULL); the merged line has no label
        with db.connect() as conn:
            labels = [row[0] for row in conn.execute("SELECT speaker_label FROM transcript_segments WHERE start_time>16 AND start_time<18.5 ORDER BY start_time")]
            conn.execute("UPDATE transcript_segments SET speaker_label='SPEAKER_09' WHERE start_time>17 AND start_time<18.5")
        answer = self.act([{'do': 'merge', 'lines': ['L3', 'L4'], 'character': 'Mai'}])
        self.assertEqual(answer['refused'], [], labels)
        self.assertEqual(db.one("SELECT speaker_label FROM transcript_segments WHERE start_time=16.5 AND superseded_by IS NULL")['speaker_label'], '')

    def test_merge_refuses_far_or_non_neighbouring_lines(self):
        self.assertIn('another line', self.act([{'do': 'merge', 'lines': ['L1', 'L3']}])['refused'][0]['reason'])
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET end_time=2.0 WHERE id='t1'")
        self.assertIn('silence', self.act([{'do': 'merge', 'lines': ['L1', 'L2'], 'character': 'Mai'}])['refused'][0]['reason'])

    def test_every_action_leaves_the_persons_lines_alone(self):
        for action in ({'do': 'rewrite', 'line': 'L5', 'text': 'ありがと'}, {'do': 'retime', 'line': 'L5', 'from': 18.5, 'to': 19.6},
                       {'do': 'split', 'line': 'L5', 'at': 19, 'texts': ['あり', 'がとう']}, {'do': 'merge', 'lines': ['L4', 'L5']},
                       {'do': 'speaker', 'lines': ['L5'], 'character': 'Mai'}, {'do': 'leave', 'lines': ['L5']}):
            answer = self.act([action])
            self.assertEqual(answer['applied'], [], action)
            self.assertIn('person', answer['refused'][0]['reason'], action)
        # a speaker the person set on an automatic line is the person's too
        answer = self.act([{'do': 'rewrite', 'line': 'L1', 'text': 'いつも一緒'}], cut='c2')
        self.assertIn('person', answer['refused'][0]['reason'])

    def test_an_edit_after_the_agent_blocks_its_undo(self):
        decision = self.act([{'do': 'rewrite', 'line': 'L3', 'text': 'ねえ'}])['applied'][0]['decision_id']
        head = [r for r in current() if r['start_time'] == 16.5][0]
        with db.connect() as conn:  # the person edits the agent's line
            conn.execute("UPDATE transcript_segments SET superseded_by='x' WHERE id=?", (head['id'],))
        self.assertEqual(self.client.post(f'/api/agent-decisions/{decision}/undo').status_code, 409)


class ReferencesTest(Base):
    def setUp(self):
        super().setUp()
        with db.connect() as conn:
            for sample, character, vector in (('s-mai', MAI, [1.0, 0.0, 0.0]), ('s-mai2', MAI, [0.9, 0.1, 0.0]), ('s-sak', SAKUTA, [0.95, 0.05, 0.0])):
                conn.execute("""INSERT INTO character_voice_samples(id,character_context_id,episode_id,start_time,end_time,embedding_json,model_id,ranges_json)
                    VALUES (?,?,'e',1,3,?,'m',?)""", (sample, character, json.dumps(vector), json.dumps([{'start_time': 1, 'end_time': 3}])))
            # a line the voice match gave to Sakuta and the agent then gave to Mai
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,character_context_id,speaker_source,origin,superseded_by)
                VALUES ('old','e',41,44,'そうか',?, 'voice','model','new')""", (SAKUTA,))
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,character_context_id,speaker_source,origin,parent_id)
                VALUES ('new','e',41,44,'そうか',?, 'agent','model','old')""", (MAI,))
        folder = media.voice_reference_path('p', 's-mai').parent
        folder.mkdir(parents=True, exist_ok=True)
        for sample in ('s-mai', 's-mai2', 's-sak'):
            (folder / f'{sample}.wav').write_bytes(b'RIFF')

    def refs(self, actions, **extra):
        return self.client.post('/api/episodes/e/review-agent/voice-references', json={'actions': actions, 'run_id': self.run, **extra})

    def test_report_names_confusable_samples_and_wrong_picks(self):
        report = self.client.get('/api/episodes/e/review-agent/voice-references').json()
        by_name = {entry['character']: entry for entry in report['characters']}
        sakuta = by_name['Sakuta']
        self.assertEqual(sakuta['samples'][0]['nearest_other']['character'], 'Mai')
        self.assertIn('warning', sakuta['samples'][0])
        self.assertEqual(sakuta['this_episode']['voice_picked_wrongly'], 1)
        self.assertEqual(sakuta['samples'][0]['made_by'], 'person')
        self.assertIn('candidate_lines', sakuta)
        self.assertNotIn('Unregistered 1', by_name)

    def test_add_queues_a_sample_job_and_undo_cancels_it(self):
        refused = self.refs([{'do': 'add', 'character': 'Mai', 'lines': ['t8']}]).json()
        self.assertIn('not Mai', refused['refused'][0]['reason'])
        too_short = self.refs([{'do': 'add', 'character': 'Mai', 'ranges': [[1, 1.5]]}]).json()
        self.assertIn('at least', too_short['refused'][0]['reason'])
        card = self.refs([{'do': 'add', 'character': 'Unregistered 1', 'ranges': [[1, 4]]}]).json()
        self.assertIn('Unregistered', card['refused'][0]['reason'])
        answer = self.refs([{'do': 'add', 'character': 'Mai', 'lines': ['t6'], 'why': 'clear voice'}]).json()
        self.assertEqual(answer['refused'], [])
        job = db.one('SELECT pipeline,status,payload_json FROM jobs WHERE id=?', (answer['applied'][0]['job_id'],))
        self.assertEqual((job['pipeline'], job['status']), ('voice_sample', 'queued'))
        self.assertEqual(json.loads(job['payload_json'])['ranges'], [{'start_time': 21.0, 'end_time': 25.0}])
        self.assertEqual(self.undo_run()['conflicts'], [])
        self.assertEqual(db.one('SELECT status FROM jobs WHERE id=?', (answer['applied'][0]['job_id'],))['status'], 'cancelled')

    def test_undo_of_an_added_sample_removes_it(self):
        answer = self.refs([{'do': 'add', 'character': 'Mai', 'lines': ['t6']}]).json()
        job = answer['applied'][0]['job_id']
        with db.connect() as conn:  # the audio worker made the sample
            conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (job,))
            conn.execute("""INSERT INTO character_voice_samples(id,character_context_id,episode_id,start_time,end_time,embedding_json,model_id)
                VALUES (?,?,'e',21,25,'[1,0,0]','m')""", (job, MAI))
        report = self.client.get('/api/episodes/e/review-agent/voice-references?character=Mai').json()
        self.assertIn('reviewer', [s['made_by'] for s in report['characters'][0]['samples']])
        self.assertEqual(self.undo_run()['conflicts'], [])
        self.assertIsNone(db.one('SELECT id FROM character_voice_samples WHERE id=?', (job,)))

    def test_remove_needs_why_and_the_persons_word_and_undo_restores(self):
        self.assertIn('why', self.refs([{'do': 'remove', 'sample': 's-mai2'}]).json()['refused'][0]['reason'])
        self.assertIn('Ask them', self.refs([{'do': 'remove', 'sample': 's-mai2', 'why': 'music'}]).json()['refused'][0]['reason'])
        self.assertIn('only sample', self.refs([{'do': 'remove', 'sample': 's-sak', 'why': 'x', 'person_agreed': 'yes'}]).json()['refused'][0]['reason'])
        dry = self.refs([{'do': 'remove', 'sample': 's-mai2', 'why': 'music', 'person_agreed': 'yes, remove it'}], dry_run=True).json()
        self.assertEqual(len(dry['applied']), 1)
        self.assertIsNotNone(db.one("SELECT id FROM character_voice_samples WHERE id='s-mai2'"))
        answer = self.refs([{'do': 'remove', 'sample': 's-mai2', 'why': 'music', 'person_agreed': 'yes, remove it'}]).json()
        self.assertEqual(answer['refused'], [])
        live = media.voice_reference_path('p', 's-mai2')
        self.assertFalse(live.exists())
        self.assertIsNone(db.one("SELECT id FROM character_voice_samples WHERE id='s-mai2'"))
        self.assertEqual(self.undo_run()['conflicts'], [])
        self.assertIsNotNone(db.one("SELECT embedding_json FROM character_voice_samples WHERE id='s-mai2'"))
        self.assertTrue(live.exists())


if __name__ == '__main__':
    unittest.main()
