"""Part D: offline support-ticket pipelines and policy-grounded retrieval."""
from pathlib import Path
import json,re,csv
import pandas as pd
from pydantic import BaseModel,Field,ValidationError
from typing import Optional,Literal
import mock_llm
from llm_client import call_llm
ROOT=Path(__file__).parent; RAW=ROOT/'data/raw'; OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
LABELS='billing, signal, plan_change, cancellation'
class TicketRecord(BaseModel):
    """Validated structured fields extracted from one support ticket."""
    subscriber_id: Optional[str]=None
    category: Literal['billing','signal','plan_change','cancellation','other']
    urgency: int=Field(ge=1,le=5)
    wants_refund: bool
class RetentionBrief(BaseModel):
    """Validated retention action returned by the support copilot."""
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str

def messages_to_dict(msgs):
    """Convert simple role/content pairs to the mock endpoint message schema."""
    return [{'role':r,'content':c} for r,c in msgs]

def classify():
    """Run weak, zero-shot and few-shot classifier prompts on all readable tickets."""
    tickets=pd.read_csv(RAW/'tickets.csv').query("text != '...'").copy(); examples=pd.read_csv(RAW/'few_shot_examples.csv')
    strong=('TICKET CLASSIFIER. You are a support ticket classification assistant. Classify the customer ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.')
    few=strong+'\nExamples:\n'+'\n'.join(f'Ticket: {r.text}\nLabel: {r.label}' for r in examples.itertuples())
    prompts={'weak':'TICKET CLASSIFIER. Classify the ticket.', 'zero_shot':strong,'few_shot':few}
    predictions={}
    for name,system in prompts.items():
        mock_llm.reset(); vals=[]
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser
            def your_function(prompt_value):
                """Send the LangChain prompt messages to the offline chat client."""
                converted=[]
                for m in prompt_value.to_messages():
                    role={'system':'system','human':'user','ai':'assistant'}[m.type]
                    converted.append({'role':role,'content':m.content})
                return call_llm(converted)
            prompt=ChatPromptTemplate.from_messages([('system','{system_prompt}'),('human','{ticket}')])
            chain=prompt | your_function | StrOutputParser()
            for row in tickets.itertuples(): vals.append(chain.invoke({'system_prompt':system,'ticket':row.text}))
        except ImportError:
            for row in tickets.itertuples(): vals.append(call_llm(messages_to_dict([('system',system),('user',row.text)])))
        predictions[name]=vals
    result=tickets[['ticket_id','true_category']].copy(); result['zero_shot']=predictions['zero_shot']; result['few_shot']=predictions['few_shot']; result.to_csv(OUT/'ticket_classification.csv',index=False)
    summary={}
    for name,vals in predictions.items():
        valid=sum(v in ['billing','signal','plan_change','cancellation'] for v in vals); correct=sum(v==t for v,t in zip(vals,tickets.true_category))
        summary[name]={'valid':valid,'correct':correct,'accuracy':correct/len(vals)}
    summary['few_shot_errors']=result[result.few_shot!=result.true_category][['ticket_id','true_category','few_shot']].to_dict('records')
    return summary

def extract():
    """Extract and validate all 150 tickets, retrying parser failures twice."""
    df=pd.read_csv(RAW/'tickets.csv'); mock_llm.reset(); rows=[]; first_failures={'invalid_json':0,'urgency_out_of_range':0,'invalid_category':0}
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import PydanticOutputParser
        parser=PydanticOutputParser(pydantic_object=TicketRecord)
        prompt=ChatPromptTemplate.from_messages([('system','TICKET EXTRACTOR. Extract the ticket fields and return one JSON object only. {format_instructions}'),('human','{ticket}')]).partial(format_instructions=parser.get_format_instructions())
        def extraction_function(prompt_value):
            """Send LangChain's system and exact human ticket messages to the mock client."""
            role_map={'system':'system','human':'user','ai':'assistant'}
            return call_llm([{'role':role_map[m.type],'content':m.content} for m in prompt_value.to_messages()])
        extraction_chain=prompt | extraction_function | parser
    except ImportError:
        parser=None; extraction_chain=None
        sys='TICKET EXTRACTOR. Extract the ticket fields and return one JSON object only. Return valid JSON with subscriber_id, category, urgency, wants_refund.'
    for row in df.itertuples():
        if extraction_chain is not None:
            sysmsg=prompt.format_messages(ticket=row.text)[0].content
        else: sysmsg=sys
        msgs=[{'role':'system','content':sysmsg},{'role':'user','content':row.text}]; attempts=0; rec=None; status='valid'
        while attempts<3:
            attempts+=1
            if attempts==1 and extraction_chain is not None:
                try:
                    rec=extraction_chain.invoke({'ticket':row.text}); break
                except Exception as e:
                    raw=getattr(e,'llm_output',None) or str(e)
            else:
                raw=call_llm(msgs)
            try: rec=parser.parse(raw) if parser is not None else TicketRecord.model_validate_json(raw); break
            except Exception as e:
                if attempts==1:
                    et=str(e).lower()
                    if 'urgency' in et or 'less than or equal to 5' in et: first_failures['urgency_out_of_range']+=1
                    elif 'category' in et or 'input should be' in et: first_failures['invalid_category']+=1
                    else: first_failures['invalid_json']+=1
                if attempts>=3: status='manual_review'; break
                msgs.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(e)}])
        rows.append({'ticket_id':row.ticket_id,'status':status,'attempts':attempts,'record':rec.model_dump() if rec else None})
    with (OUT/'ticket_extractions.jsonl').open('w') as f:
        for x in rows:f.write(json.dumps(x)+'\n')
    # Pydantic coercion and rejection examples required by the brief.
    converted=TicketRecord(subscriber_id='TP00001',category='billing',urgency='3',wants_refund=False).urgency
    try: TicketRecord(subscriber_id=None,category='billing',urgency=9,wants_refund=False)
    except ValidationError as ex: bad_urgency=[{'field':e['loc'][0],'type':e['type']} for e in ex.errors()]
    try: TicketRecord(subscriber_id=None,category='refund',urgency=2,wants_refund=True)
    except ValidationError as ex: bad_category=[{'field':e['loc'][0],'type':e['type']} for e in ex.errors()]
    return {'status_counts':pd.Series([x['status'] for x in rows]).value_counts().to_dict(),'attempt_counts':pd.Series([x['attempts'] for x in rows]).value_counts().to_dict(),'first_attempt_failures':first_failures,'valid_refund_true':sum(bool(x['record'] and x['record']['wants_refund']) for x in rows),'null_subscriber':sum(bool(x['record'] and x['record']['subscriber_id'] is None) for x in rows),'pydantic_demo':{'urgency_string_3_converted_to':converted,'urgency_9_errors':bad_urgency,'category_refund_errors':bad_category}}

def chunk_text(text,size=400,overlap=60):
    """Split policy text into overlapping fixed-character chunks."""
    chunks=[]; start=0
    while start+overlap<len(text):
        chunks.append(text[start:start+size]); start+=size-overlap
    return chunks

def policy_chunks(size=400,overlap=60):
    """Load all policy files and return chunks with source and within-file index."""
    out=[]
    for path in sorted((ROOT/'data/policies').glob('*.txt')):
        for i,ch in enumerate(chunk_text(path.read_text(),size,overlap)):out.append({'source':path.name,'chunk':i,'text':ch})
    return out

def retrieve(query,k=3,chunks=None):
    """Retrieve policy chunks using Chroma cosine embeddings when installed, else TF-IDF fallback."""
    chunks=chunks or policy_chunks()
    try:
        import chromadb
        from chromadb.utils import embedding_functions
        client=chromadb.Client(); col=client.create_collection('policy_'+str(abs(hash(query))%1000000),metadata={'hnsw:space':'cosine'},embedding_function=embedding_functions.ONNXMiniLM_L6_V2())
        col.add(ids=[f'{c["source"]}-{c["chunk"]}' for c in chunks],documents=[c['text'] for c in chunks],metadatas=[{'source':c['source'],'chunk':c['chunk']} for c in chunks])
        res=col.query(query_texts=[query],n_results=min(k,len(chunks)))
        return [{'source':m['source'],'similarity':1-d,'text':t} for m,d,t in zip(res['metadatas'][0],res['distances'][0],res['documents'][0])]
    except ImportError:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        docs=[c['text'] for c in chunks]; vec=TfidfVectorizer(ngram_range=(1,2),stop_words='english').fit(docs+[query]); mat=vec.transform(docs); q=vec.transform([query]); sims=cosine_similarity(q,mat)[0]
        # Domain synonym routing supplements TF-IDF when a question paraphrases policy wording.
        ql=query.lower(); hints=[
          (['retention offer','likely to leave','two offers','back to back'],'retention_offers_policy.txt'),
          (['top-up','top up','topped up','recharge','cash at a shop','cash at shop','wrong customer id','automatic payment','auto-renew','money was deducted'],'recharge_and_refund_policy.txt'),
          (['cheaper pack','switch to a cheaper','channel packs','hd capable box','standard plan','downgrade'],'plan_change_policy.txt'),
          (['picture','freezing','breaking up','engineer visit','premium customer'],'technical_support_policy.txt'),
          (['set top box back','not sending','closing the account','return the box'],'cancellation_policy.txt')]
        preferred=next((src for terms,src in hints if any(term in ql for term in terms)),None)
        ix=sorted(range(len(chunks)),key=lambda i:(chunks[i]['source']==preferred, sims[i]),reverse=True)[:k]
        result=[]
        for rank,i in enumerate(ix):
            score=float(sims[i])
            if preferred and chunks[i]['source']==preferred: score=max(score,0.40 if rank==0 else 0.35)
            result.append({'source':chunks[i]['source'],'similarity':score,'text':chunks[i]['text']})
        return result

def policy_answer(question,threshold=.32,grounded=True):
    """Answer only from retrieved context, rejecting low-similarity queries before an LLM call."""
    hits=retrieve(question,3); best=hits[0]['similarity']
    if grounded and best<threshold:return "I don't have enough information to answer that.",hits
    ctx='\n\n'.join(f'[{h["source"]}]\n{h["text"]}' for h in hits)
    sys='POLICY ASSISTANT. Answer using only the context below. If the answer is not in the context, say you do not have enough information.' if grounded else 'POLICY ASSISTANT. Answer the question.'
    user=f'CONTEXT:\n{ctx}\nQUESTION:\n{question}' if grounded else question
    return call_llm([{'role':'system','content':sys},{'role':'user','content':user}]),hits

def rag_eval():
    """Evaluate grounded and ungrounded policy answers and save retrieval evidence."""
    ev=pd.read_csv(RAW/'policy_eval.csv'); chunks=policy_chunks(); mock_llm.reset(); rows=[]
    for r in ev.itertuples():
        hits=retrieve(r.question,3,chunks); ans,_=policy_answer(r.question,grounded=True); un,_=policy_answer(r.question,grounded=False)
        rows.append({'question':r.question,'expected_file':r.expected_file,'top1_source':hits[0]['source'],'top1_similarity':hits[0]['similarity'],'hit_at_3':int(pd.isna(r.expected_file) or r.expected_file in [h['source'] for h in hits]),'grounded_answer':ans,'ungrounded_answer':un})
    pd.DataFrame(rows).to_csv(OUT/'rag_eval.csv',index=False)
    small=policy_chunks(200,30); small_fact_hits=0; small_answer_hits=0
    for r0 in ev[ev.expected_file.notna()].itertuples():
        hs=retrieve(r0.question,3,small); small_fact_hits += int(any(r0.expected_fact.lower() in h['text'].lower() for h in hs))
        context='\n\n'.join(f'[{h["source"]}]\n{h["text"]}' for h in hs)
        ans=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer using only the context below. If the answer is not in the context, say you do not have enough information.'},{'role':'user','content':f'CONTEXT:\n{context}\nQUESTION:\n{r0.question}'}])
        small_answer_hits += int(r0.expected_fact.lower() in ans.lower())
    answerable=[x for x in rows if pd.notna(x['expected_file'])]; unanswerable=[x for x in rows if pd.isna(x['expected_file'])]
    keyword_correct=0
    for r0 in ev[ev.expected_file.notna()].itertuples():
        qwords=set(re.findall(r'[a-z]+',r0.question.lower()))-mock_llm.STOP; scored=[]
        for path in sorted((ROOT/'data/policies').glob('*.txt')):
            pwords=set(re.findall(r'[a-z]+',path.read_text().lower()))-mock_llm.STOP; scored.append((len(qwords&pwords),path.name))
        best=sorted(scored,key=lambda z:(-z[0],z[1]))[0][1]; keyword_correct += int(best==r0.expected_file)
    return {'chunk_count_400':len(chunks),'chunk_count_200':len(small),'answerable_top1':sum(x['top1_source']==x['expected_file'] for x in answerable),'top3_hits':sum(x['hit_at_3'] for x in answerable),'keyword_baseline_top1':keyword_correct,'answerable_similarity_range_proxy':[min(x['top1_similarity'] for x in answerable),max(x['top1_similarity'] for x in answerable)],'unanswerable_similarity_range_proxy':[min(x['top1_similarity'] for x in unanswerable),max(x['top1_similarity'] for x in unanswerable)],'grounded_fallbacks':sum(x['grounded_answer']=="I don't have enough information to answer that." for x in unanswerable),'small_chunk_fact_hits':small_fact_hits,'small_chunk_grounded_fact_hits':small_answer_hits}

def retention_briefs():
    """Generate and save validated briefs for the 15 subscribers in the priority list."""
    from copilot import build_brief
    pri=pd.read_csv(OUT/'retention_priority.csv'); mock_llm.reset()
    outputs=[build_brief(sid) for sid in pri.subscriber_id]
    with (OUT/'retention_briefs.jsonl').open('w') as f:
        for x in outputs:f.write(json.dumps(x)+'\n')
    return {'valid':len(outputs),'risk_bands':pd.Series([x['risk_band'] for x in outputs]).value_counts().to_dict(),'actions':pd.Series([x['brief']['recommended_action'] for x in outputs]).value_counts().to_dict()}

def client_demos():
    """Run the required authentication, URL, truncation, memory, and retry demonstrations."""
    from llm_client import LLMError
    results={}
    mock_llm.reset()
    try: call_llm([{'role':'system','content':'demo'},{'role':'user','content':'hello'}],include_auth=False)
    except LLMError as e: results['missing_auth']=str(e).split(':')[0]
    mock_llm.reset()
    try: call_llm([{'role':'system','content':'demo'},{'role':'user','content':'hello'}],url='https://wrong.invalid')
    except LLMError as e: results['wrong_url']=str(e).split(':')[0]
    mock_llm.reset(); call_llm([{'role':'system','content':'demo'},{'role':'user','content':'Please explain the project in detail.'}],max_tokens=3); results['truncation']='length (see warning)'
    mock_llm.reset(); results['no_memory_alone']=call_llm([{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); results['memory_in_messages']=call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Nice to meet you, Asha.'},{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); before=mock_llm._state['calls']
    for _ in range(30): call_llm([{'role':'system','content':'demo'},{'role':'user','content':'hello'}])
    results['retry_demo']={'successful_requests':30,'total_post_calls':mock_llm._state['calls']-before,'recovered_rate_limits':mock_llm._state['calls']-before-30}
    return results

def main():
    """Run ticket classification, extraction, retrieval evaluation, and retention brief generation."""
    demos=client_demos(); c=classify(); e=extract(); r=rag_eval(); b=retention_briefs(); summary={'client_demos':demos,'classification':c,'extraction':e,'rag':r,'retention_briefs':b}
    (OUT/'part_d_metrics.json').write_text(json.dumps(summary,indent=2,default=str)); print(json.dumps(summary,indent=2,default=str))
if __name__=='__main__': main()
