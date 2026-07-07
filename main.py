
import json
from typing import TypedDict, List, Literal
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

llm = ChatOllama(model="gemma4:latest", temperature=0)
# first the base which reads the data from the file and tells if skip,skim or imp
class eval_doc(BaseModel):
    "you read the whole data each and every pages and give rough idea about which pages ,or topics to skip ,skim or are important"
    pages : str = Field(description="give pages based on evaluation (10-30) ")
    action : Literal["MUST_READ","SKIM","SKIP"] = Field(description="must read  are the onces which are very important ,skim are the onces which are intro or other which are semi important or have generic info and skip which the user shoudl not read")
    justification : str = Field(description=" One-sentence clear reason for this action based on the timeline constraint")

# second where the agent will check if the topics are followed or covered if it thinks certain are not then it goes on net and finds them
class topics_checks(BaseModel):
    "u will check the syllabus topics and see and note down which all topics are covered in text and which all are missing"
    topics_covered : list[list]
    topics_uncovered : list[list]



# then the state  classs which has syllabus ,query {roadmap), qp ,topics covered, topics uncovered , time 
class State(TypedDict):
    pdf : str
    query : str
    questionpapers : str
    time : str
    syllabus : str
    output :str
    topics_covered: List[str]    
    topics_uncovered: List[str]
#node to read the data 
def read_doc(state : State):
    syllabus = state["syllabus"]
    time = state["time"]
    pdf = state["pdf"]
    prompt = f"""
    You are an academic expert who has very strong knowledge and knows what is important and what is not.
    
    Syllabus Topics to cover: {syllabus}
    Time duration remaining: {time}
    
    CRITICAL CONSTRAINT: You ONLY have access to the textbook text provided below. Do NOT assume any other pages exist. Only evaluate and mention the exact page numbers listed inside the brackets like '[Page X]'.
    
    Actual Textbook Content:
    {pdf}
    
    TASK:
    Analyze the Textbook Content against the Syllabus. Identify and group the exact page numbers into three distinct categories based on the remaining time:
    1. **Skip:** Pages that are irrelevant to the syllabus.
    2. **Skim:** Pages that are introductory or less critical.
    3. **Important (Must Read):** Pages covering core syllabus concepts.
    """
    result = llm.invoke(prompt)
    print("\n--- 📖 Academic Advisor Analysis ---")
    print(result.content) 
    print("------------------------------------\n")
    
    return {"output" : result.content}
    

# to fetch data from the internet 
def fetch_data(state : State ):
    time = state["time"]
    syllabus = state["syllabus"]
    uncovered = state["topics_uncovered"]
    combined_result= ""
    
    prompt = f" you will fetch good content from the data according to the syllabus and the time being {time} and topics {uncovered}"
    for topic in uncovered:
        
        result = llm.invoke(prompt)

        combined_result += f"\n content of {topic} \n {result.content}"
    return {"output" : combined_result}

#node to think if we need to fetch data or not 
def fetchdatacondition(state : State):
    if len(state["topics_uncovered"]) ==0:
        return "end"
    else :
        return "fetch"
    

# third the onces if the request is about the data plan or student asking for road map and what resocures for it 
def roadmap(state :State):
    prompt = " create road map as an expert in this field also provide the evidenc why you chose this road map and give user soild industry read roadmap"
    result = llm.invoke(prompt)
    return {"output" : result.content}

# then  creating nodes of read ,ai check with condtion for the node condition ,and last checks if condition not met then  it will find it and then will provide out put
workflow = StateGraph(State)

workflow.add_node("read_doc", read_doc)
workflow.add_node("fetch_data", fetch_data)
workflow.add_node("roadmap", roadmap)

workflow.set_entry_point("roadmap")

workflow.add_edge("roadmap" , "read_doc")

workflow.add_conditional_edges("read_doc", fetchdatacondition,
        {
            "fetch" : "fetch_data",
            "end" : END
        }
)
workflow.add_edge("fetch_data",END)

app = workflow.compile()

if __name__ == "__main__":
    
    # Simulating your copied and pasted text content directly here!
    copied_textbook_data = """
    [Page 1] Introduction to AI and Computing. In this chapter, we explore the origins of computing engines from the 19th century onwards, focusing heavily on historical frameworks and introductory philosophy.
    
    [Page 2] Mathematical Analysis of Linear Regression. The core objective of an Ordinary Least Squares (OLS) algorithm operates by minimizing the total sum of squared residuals. The optimization follows the matrix calculus format to compute weight matrices.
    
    [Page 3] Practical implementation of decision trees. Using Python libraries, an engineer can easily initialize trees by running from sklearn.tree import DecisionTreeClassifier.
    """
    
    initial_state = {
        "pdf": copied_textbook_data,
        "query": "Give me an overview map",
        "questionpapers": "exam.pdf",
        "time": "3 days until final exam",
        "syllabus": "Linear Regression Math Derivation and Convolutional Neural Networks",
        "output": "",
        "topics_covered": [],
        # Since CNNs are completely missing from our copied text block, we add it here to trigger the fetch node
        "topics_uncovered": ["Convolutional Neural Networks"],
    }
    
    print("\n🚀 Executing Live Production Graph Execution Pipeline...")
    for event in app.stream(initial_state):
        # This loops every time a node finishes running
        for node_name, node_output in event.items():
            print(f"✔️  [FINISHED] Node '{node_name}' successfully executed!")
            print(f"📂 State Update Data: {list(node_output.keys())}")
            print("-" * 40)
            
            # Save the final text output to print at the very end
            if "output" in node_output:
                final_text = node_output["output"]

    print("\n" + "="*60)
    print("🏁 FINAL GENERATED STUDY COMPILATION")
    print("="*60)
    print(final_text)
    