from rawviewer_mcp.stdio_guard import claim_stdout

if __name__ == "__main__":
    claim_stdout()
    from rawviewer_mcp.server import main

    raise SystemExit(main())
