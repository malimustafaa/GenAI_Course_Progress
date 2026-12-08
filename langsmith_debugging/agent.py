from typing import Annotated
from langgraph.graph import START, END
from langgraph.graph.state import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
import os
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langgraph.prebuilt import tools_condition

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "true"
os.environ['LANGSMITH_PROJECT'] = "TestProject"

#llm loading
from langchain.chat_models import init_chat_model
llm = init_chat_model("groq:openai/gpt-oss-20b")

#creating state class
class State(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

def make_tool_graph():
    ## Graph with tool call
    @tool
    def add(a:float,b:float):
        """Adding two numbers"""
        return a+b
    
    tools = [add]

    #binding tool with llm
    llm_with_tool = llm.bind_tools(tools)

    #main llm calling function
    def call_llm_model(state:State):
       return {"messages":[llm_with_tool.invoke(state["messages"])]}

    ##Graph
    builder = StateGraph(State)

    ## two nodes we require, one is tool_calling_llm, one is tools as u can see graph above
    builder.add_node("call_llm_model",call_llm_model)

    builder.add_node("tools",ToolNode(tools)) 

    ## Adding the edges
    builder.add_edge(START,"call_llm_model")

    ##now we know the second edge as we can see in the graph is a condition edge, so we use tool_condition for putting conditional edges
    builder.add_conditional_edges("call_llm_model",
                                #If the latest message from assistant is a tool call -> tool_condition routes to tools
                                #If the latest message from assistant is not a tool call -> tool_condition routes to END
                                tools_condition
                                )
    builder.add_edge("tools","call_llm_model") # just from tools to end we create a seperate edge, coz the other part (tool_calling_llm -> end) 
    # is already being handfled in the above edge that if 
    # not a tool call then go to end

    ## COMPILING THE GRAPH 
    graph = builder.compile()

    return graph


#calling main function
tool_agent = make_tool_graph()


