# dsma_lecture_12
Codebase for lecture 12 in the DSMA course - semester B 2026

## Main additions

> agentic_nyc_tlc.py - contains tools implemented natively into the agent as part of the langgraph agent implementation (this is the monolithic implementation where tools are tightly coupled to the agent)

We then split it into the following:

> mcp trip_server.py - showcases how "external" tools are defined and adapted to work independently with agents

> mcp trip_client.py - showcases the implementation of the MCP client that connects to an external MCP server to work with external tools