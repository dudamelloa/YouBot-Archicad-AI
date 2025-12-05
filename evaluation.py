import os
import traceback
from dotenv import load_dotenv
from langsmith import Client, evaluate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.agents import create_agent
from langchain.tools import tool

# Load environment variables
load_dotenv()

# =======================================================
# 1. AGENT RECREATION (For isolated testing)
# =======================================================

def build_test_agent():
    """Build the agent with Pinecone retriever for evaluation purposes."""
    index_name = os.getenv("PINECONE_INDEX_NAME", "chatbot-transcripts")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Define tool using @tool decorator
    @tool
    def youtube_search(query: str) -> str:
        """Searches for information within the videos."""
        docs = retriever.invoke(query)
        return "\n\n".join([d.page_content for d in docs]) if docs else "Nothing found."
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Use create_agent from langchain.agents (v1.x style)
    agent = create_agent(
        model=llm,
        tools=[youtube_search],
        system_prompt="You are a helpful assistant. Use the search tool when necessary."
    )
    
    return agent

# Instantiate the agent
agent = build_test_agent()

# =======================================================
# 2. WRAPPER FUNCTION (Adapter for create_agent)
# =======================================================

def agent_wrapper(inputs: dict) -> dict:
    """
    Wrapper function for LangSmith evaluation.
    Takes inputs dict, returns dict with response.
    """
    prompt = inputs["question"]
    
    # Invoke agent with v1.x format
    response = agent.invoke({
        "messages": [{"role": "user", "content": prompt}]
    })
    
    # Extract the response content
    if isinstance(response, dict) and "content" in response:
        result_text = response["content"]
    elif hasattr(response, "content"):
        result_text = response.content
    else:
        # Fallback for different response structures
        if isinstance(response, dict) and "messages" in response:
             result_text = response["messages"][-1].content
        else:
             result_text = str(response)
    
    return {"answer": result_text}

# =======================================================
# 3. DATASET CREATION/SELECTION
# =======================================================

client = Client()
dataset_name = "YouBot-Golden-Dataset-v2"

# Check if dataset exists, create if not
try:
    existing_datasets = [d for d in client.list_datasets()]
    dataset = next((d for d in existing_datasets if d.name == dataset_name), None)
    
    if not dataset:
        dataset = client.create_dataset(dataset_name=dataset_name)
        
        # Add examples (Translated to English)
        # Updated questions to be specific to Archicad context
        client.create_examples(
            inputs=[
                {"question": "How do I switch between 2D floor plan and 3D views in Archicad?"},
                {"question": "How do I ensure a wall is drawn straight in Archicad?"},
                {"question": "What is the shortcut to input specific dimensions while drawing in Archicad?"},
                {"question": "How do I create a section view in Archicad?"},
                {"question": "How can I group elements together in Archicad to select them easily?"},
            ],
            outputs=[
                {"reference": "Press F2 for the 2D floor plan view and F3 for the 3D view (or Command+F2/F3 on Mac)."},
                {"reference": "Hold down the Shift key while drawing. This locks the wall to 90 degrees or 0 degrees."},
                {"reference": "Tap the Tab key once to highlight the measurement tracker, then type in the numbers and press Enter."},
                {"reference": "Select the Section tool, click the start point, hold Shift for a straight line, click the end point, and then click again to define the direction (eye icon)."},
                {"reference": "Select the elements you want to group and press Ctrl+G (or Command+G). You can also toggle grouping with Alt+G."},
            ],
            dataset_id=dataset.id,
        )
        print("✅ Dataset created successfully!")
    else:
        print(f"✅ Dataset '{dataset_name}' already exists!")
        
except Exception as e:
    print(f"⚠️  Error managing dataset: {e}")
    traceback.print_exc()

# =======================================================
# 4. DEFINE EVALUATORS (CUSTOM EVALUATORS)
# =======================================================

def qa_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    QA evaluator using LLM-as-Judge pattern.
    Compares actual response against reference using GPT-4.
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    reference = reference_outputs.get("reference", "")
    actual = outputs.get("answer", "")
    
    prompt = f"""You are evaluating an assistant's response.

Reference answer (expected):
{reference}

Actual answer (what the assistant provided):
{actual}

Determine if the actual answer contains the key information from the reference answer.
Consider these the same if they convey the same core meaning.

Respond with ONLY 'yes' or 'no'."""
    
    response = llm.invoke(prompt)
    score = "yes" in response.content.lower()
    
    return {
        "key": "qa_match",
        "score": score,
    }

def relevance_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    Evaluator that checks if response is relevant to the question.
    """
    answer = outputs.get("answer", "")
    
    # Simple heuristic: longer than 10 chars and not error message
    is_relevant = (
        len(answer) > 10 and 
        "nothing found" not in answer.lower() and
        "error" not in answer.lower()
    )
    
    return {
        "key": "relevance",
        "score": is_relevant,
    }

def completeness_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    Evaluator that checks if answer has sufficient detail.
    """
    answer = outputs.get("answer", "")
    
    # Check if answer has multiple sentences/paragraphs
    is_complete = len(answer.split(".")) > 2 and len(answer) > 50
    
    return {
        "key": "completeness",
        "score": is_complete,
    }

# =======================================================
# 5. RUN EVALUATION
# =======================================================

print("\n🚀 Starting evaluation...")
print("=" * 80)

try:
    results = evaluate(
        agent_wrapper,  # Target function
        data=dataset_name,  # Dataset name or ID
        evaluators=[
            qa_evaluator,
            relevance_evaluator,
            completeness_evaluator,
        ],
        experiment_prefix="youbot-archicad-v1",
        metadata={
            "version": "1.0",
            "model": "gpt-4o-mini",
            "agent_type": "create_agent",
            "evaluator_version": "v1.x-compatible"
        },
        max_concurrency=2,
    )
    
    print(f"✅ Evaluation finished!\n")
    
    # =======================================================
    # 6. PROCESS AND DISPLAY RESULTS
    # =======================================================
    
    # Collect and analyze results
    all_results = []
    
    print("📊 Results per case:")
    print("-" * 80)
    
    for idx, result in enumerate(all_results := list(results), 1):
        # Get run information
        run_inputs = result["run"].inputs
        run_outputs = result["run"].outputs
        
        # Get evaluation results
        eval_results = result["evaluation_results"]["results"]
        
        print(f"\n[Case {idx}]")
        print(f"  Question: {run_inputs.get('question', 'N/A')}")
        print(f"  Answer: {run_outputs.get('answer', 'N/A')[:120]}...")
        
        # Print evaluation scores
        for eval_result in eval_results:
            score_display = "✅ Yes" if eval_result.score else "❌ No" if isinstance(eval_result.score, bool) else f"{eval_result.score:.2f}"
            print(f"    • {eval_result.key}: {score_display}")
    
    # Calculate aggregate metrics
    print("\n" + "=" * 80)
    print("📈 GENERAL SUMMARY")
    print("=" * 80)
    
    count = len(all_results)
    if count > 0:
        print(f"✅ Total cases evaluated: {count}")
        print(f"📊 Experiment: {results.experiment_name}")
        
        # Calculate per-evaluator scores
        evaluator_scores = {}
        for result in all_results:
            for eval_result in result["evaluation_results"]["results"]:
                key = eval_result.key
                if key not in evaluator_scores:
                    evaluator_scores[key] = []
                evaluator_scores[key].append(eval_result.score)
        
        print("\n📊 Scores by metric (average):")
        for key, scores in evaluator_scores.items():
            # Handle both boolean and numeric scores
            if all(isinstance(s, bool) for s in scores):
                avg_score = sum(scores) / len(scores)
                print(f"  • {key}: {avg_score:.1%} ({sum(scores)}/{len(scores)})")
            else:
                avg_score = sum(scores) / len(scores)
                print(f"  • {key}: {avg_score:.2f}")
    
    # View in LangSmith UI
    print("\n" + "=" * 80)
    print("🌐 ACCESS DETAILED RESULTS")
    print("=" * 80)
    print(f"\n📍 Link: https://smith.langchain.com/datasets/{dataset_name}")
    print("\nYou can:")
    print("  • View all cases and responses")
    print("  • Compare different experiments")
    print("  • Analyze performance metrics")
    print("  • Export results for analysis")
    
except Exception as e:
    print(f"\n❌ ERROR during evaluation:\n")
    print(f"   {str(e)}\n")
    print("🔍 Full details:")
    print("-" * 80)
    traceback.print_exc()
    print("-" * 80)