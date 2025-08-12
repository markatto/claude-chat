#!/usr/bin/env python3
"""Claude Chat - Two-step chat client with conversation continuity.

Usage:
  claude-chat [options]
  claude-chat --save-config [options]
  claude-chat (-h | --help)

Options:
  -h --help                         Show this help message
  --model=<model>                   Model to use
  --max-context-summaries=<n>       Number of previous summaries to load [default: 5]
  --max-response-tokens=<n>         Max tokens for initial response [default: 2048]
  --max-rewrite-tokens=<n>          Max tokens for rewrite [default: 1024]
  --max-summary-tokens=<n>          Max tokens for summary [default: 1024]
  --context-message-limit=<n>       Number of messages to include context [default: 6]
  --verbose                         Show both original and rewritten responses
  --save-config                     Save current options to config file
  --no-markdown                     Disable markdown rendering
"""

import os
import sys
import json
import glob
from anthropic import Anthropic
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple, Dict, Any
from docopt import docopt

from rich.console import Console
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.columns import Columns
from rich.prompt import Prompt
from rich.table import Table

try:
    import tomllib
except ImportError:
    import toml as tomllib

import toml


@dataclass
class Message:
    """Single message in conversation."""
    role: str
    content: str
    
    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}
    
    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> 'Message':
        return cls(role=data["role"], content=data["content"])


@dataclass
class Config:
    """Configuration for the chat client."""
    model: str = "claude-3-5-sonnet-20241022"
    max_context_summaries: int = 5
    max_response_tokens: int = 2048
    max_rewrite_tokens: int = 1024
    max_summary_tokens: int = 1024
    context_message_limit: int = 6
    api_key: Optional[str] = None
    
    @classmethod
    def from_file(cls, path: Path) -> 'Config':
        """Load config from TOML file."""
        if not path.exists():
            return cls()
        
        try:
            with open(path, 'rb') as f:
                data = tomllib.load(f) if hasattr(tomllib, 'load') else tomllib.loads(f.read().decode())
            return cls(**{k: v for k, v in data.items() if k in cls.__annotations__})
        except Exception as e:
            Console().print(f"[yellow]Warning: Failed to load config: {e}[/yellow]")
            return cls()
    
    def save(self, path: Path) -> None:
        """Save config to TOML file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in asdict(self).items() if v is not None}
        with open(path, 'w') as f:
            toml.dump(data, f)
    
    def merge_with_args(self, args: Dict[str, Any]) -> 'Config':
        """Create new config with CLI arguments overriding file values."""
        updates = {}
        
        # Parse CLI arguments
        if args.get('--model'):
            updates['model'] = args['--model']
        
        for key, cli_flag in [
            ('max_context_summaries', '--max-context-summaries'),
            ('max_response_tokens', '--max-response-tokens'),
            ('max_rewrite_tokens', '--max-rewrite-tokens'),
            ('max_summary_tokens', '--max-summary-tokens'),
            ('context_message_limit', '--context-message-limit'),
        ]:
            if args.get(cli_flag):
                try:
                    updates[key] = int(args[cli_flag])
                except (ValueError, TypeError):
                    pass
        
        return Config(**{**asdict(self), **updates})


class ConversationManager:
    """Manages conversation state, history, and summaries."""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.messages: List[Message] = []
        self.summaries: List[Dict[str, Any]] = []
        
    def load_summaries(self) -> None:
        """Load all previous conversation summaries."""
        self.summaries = []
        summary_files = sorted(glob.glob(str(self.data_dir / 'summary_*.json')))
        
        for filepath in summary_files:
            try:
                with open(filepath) as f:
                    self.summaries.append(json.load(f))
            except Exception as e:
                Console().print(f"[red]Failed to load {filepath}: {e}[/red]")
    
    def build_context(self, max_summaries: int) -> Optional[str]:
        """Build context string from recent summaries."""
        if not self.summaries:
            return None
        
        context_parts = ["Previous conversation context:"]
        for summary in self.summaries[-max_summaries:]:
            date = summary.get('date', 'Unknown date')
            summary_text = summary.get('summary', '')
            context_parts.append(f"\n[{date}]\n{summary_text}")
        
        return "\n".join(context_parts)
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to the conversation."""
        self.messages.append(Message(role, content))
    
    def get_messages_for_api(self) -> List[Dict[str, str]]:
        """Get messages formatted for API call."""
        return [msg.to_dict() for msg in self.messages]
    
    def save_conversation(self, summary: Optional[str] = None) -> Path:
        """Save conversation and optional summary."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save full conversation
        conv_file = self.data_dir / f"conversation_{timestamp}.json"
        with open(conv_file, 'w') as f:
            json.dump(self.get_messages_for_api(), f, indent=2)
        
        # Save summary if provided
        if summary:
            summary_file = self.data_dir / f"summary_{timestamp}.json"
            summary_data = {
                "date": datetime.now().isoformat(),
                "summary": summary,
                "conversation_file": str(conv_file.name)
            }
            with open(summary_file, 'w') as f:
                json.dump(summary_data, f, indent=2)
        
        return conv_file


class ClaudeClient:
    """Wrapper for Anthropic client with two-step generation."""
    
    def __init__(self, api_key: str, config: Config):
        self.client = Anthropic(api_key=api_key)
        self.config = config
        self.console = Console()
    
    def generate_two_step(self, messages: List[Dict[str, str]], 
                         context: Optional[str] = None) -> Tuple[str, str]:
        """Generate response in two steps: initial and rewritten."""
        
        # Build system prompt
        system_prompt = "Answer the user's question directly and thoroughly."
        if context:
            system_prompt = f"{context}\n\n{system_prompt}"
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console,
            transient=True
        ) as progress:
            # Step 1: Generate initial response
            task = progress.add_task("[cyan]Generating response...", total=None)
            
            initial = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_response_tokens,
                messages=messages,
                system=system_prompt
            )
            initial_text = initial.content[0].text
            
            # Step 2: Rewrite for clarity
            progress.update(task, description="[cyan]Rewriting for clarity...")
            
            rewrite_request = [{
                "role": "user", 
                "content": f"""Rewrite this response to be more direct and clear. 
Maintain all factual content but improve the prose - remove unnecessary scaffolding, 
hedging, and meta-commentary. Be concise without losing meaning.

Original response:
{initial_text}"""
            }]
            
            final = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_rewrite_tokens,
                messages=rewrite_request,
                system="You rewrite text for clarity and directness. Output only the rewritten version."
            )
            
        return final.content[0].text, initial_text
    
    def generate_summary(self, messages: List[Dict[str, str]]) -> str:
        """Generate a summary of the conversation."""
        if not messages:
            return ""
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console,
            transient=True
        ) as progress:
            task = progress.add_task("[cyan]Generating summary...", total=None)
            
            conversation_text = "\n".join([
                f"{msg['role']}: {msg['content']}" for msg in messages
            ])
            
            summary_request = [{
                "role": "user",
                "content": f"""Summarize this conversation, focusing only on information 
that would be useful for continuity in future conversations. Include:
- Key topics discussed
- Any important decisions or conclusions
- Technical details or solutions found
- User preferences or context revealed
- Unresolved questions

Keep it concise but complete. Conversation:

{conversation_text}"""
            }]
            
            response = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_summary_tokens,
                messages=summary_request,
                system="You create concise summaries for conversation continuity."
            )
            
        return response.content[0].text


class ChatUI:
    """Handles all user interface interactions."""
    
    def __init__(self, config: Config, render_markdown: bool = True):
        self.console = Console()
        self.config = config
        self.render_markdown = render_markdown
    
    def display_welcome(self, num_summaries: int, num_used: int) -> None:
        """Display welcome message."""
        self.console.print(f"\n[bold cyan]Claude Two-Step Chat[/bold cyan] (model: {self.config.model})")
        
        if num_summaries:
            self.console.print(
                f"[dim]Loaded {num_summaries} previous summaries, "
                f"using last {num_used} for context[/dim]"
            )
        
        self.console.print(
            "[dim]Commands: 'exit' to quit, 'config' to show config, "
            "'history' to show conversation[/dim]\n"
        )
    
    def display_message(self, message: Message) -> None:
        """Display a single message with formatting."""
        if message.role == "user":
            title = "[bold blue]You[/bold blue]"
            border_style = "blue"
        else:
            title = "[bold green]Claude[/bold green]"
            border_style = "green"
        
        content = Markdown(message.content) if self.render_markdown else message.content
        self.console.print(Panel(content, title=title, border_style=border_style))
    
    def display_comparison(self, original: str, rewritten: str) -> None:
        """Display original and rewritten responses side by side."""
        self.console.print("\n[bold]Original vs Rewritten:[/bold]")
        
        original_content = Markdown(original) if self.render_markdown else original
        rewritten_content = Markdown(rewritten) if self.render_markdown else rewritten
        
        original_panel = Panel(
            original_content,
            title="[yellow]Original[/yellow]",
            border_style="yellow"
        )
        rewritten_panel = Panel(
            rewritten_content,
            title="[green]Rewritten[/green]",
            border_style="green"
        )
        
        self.console.print(Columns([original_panel, rewritten_panel], equal=True))
    
    def display_config(self) -> None:
        """Display configuration in a table."""
        table = Table(title="Current Configuration")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in asdict(self.config).items():
            if key != 'api_key':  # Don't display API key
                display_key = key.replace('_', ' ').title()
                table.add_row(display_key, str(value))
        
        self.console.print(table)
    
    def display_history(self, messages: List[Message]) -> None:
        """Display conversation history."""
        self.console.print("\n[bold]Conversation History:[/bold]")
        for message in messages:
            self.display_message(message)
    
    def get_input(self) -> str:
        """Get user input."""
        return Prompt.ask("[bold blue]You[/bold blue]")
    
    def confirm(self, message: str, default: bool = False) -> bool:
        """Get yes/no confirmation."""
        choices = ["y", "n"]
        default_str = "y" if default else "n"
        response = Prompt.ask(message, choices=choices, default=default_str)
        return response == "y"


class ChatApplication:
    """Main application orchestrator."""
    
    def __init__(self, args: Dict[str, Any]):
        self.args = args
        self.console = Console()
        
        # Setup paths
        self.config_dir = self._get_config_dir()
        self.data_dir = self._get_data_dir()
        
        # Load and merge configuration
        self.config = Config.from_file(self.config_dir / 'config.toml')
        self.config = self.config.merge_with_args(args)
        
        # Initialize components
        self.conversation = ConversationManager(self.data_dir)
        self.ui = ChatUI(self.config, render_markdown=not args.get('--no-markdown'))
        
        # Get API key and create client
        api_key = self._get_api_key()
        self.claude = ClaudeClient(api_key, self.config)
        
        self.verbose = args.get('--verbose', False)
    
    def _get_config_dir(self) -> Path:
        """Get XDG config directory."""
        xdg_config = os.environ.get('XDG_CONFIG_HOME')
        if xdg_config:
            return Path(xdg_config) / 'claude-chat'
        return Path.home() / '.config' / 'claude-chat'
    
    def _get_data_dir(self) -> Path:
        """Get XDG data directory."""
        xdg_data = os.environ.get('XDG_DATA_HOME')
        if xdg_data:
            return Path(xdg_data) / 'claude-chat'
        return Path.home() / '.local' / 'share' / 'claude-chat'
    
    def _get_api_key(self) -> str:
        """Get API key from env, config, or prompt."""
        # Check environment
        key = os.environ.get("ANTHROPIC_API_KEY")
        if key:
            return key
        
        # Check config
        if self.config.api_key:
            return self.config.api_key
        
        # Prompt user
        self.console.print("[yellow]Set ANTHROPIC_API_KEY or enter it now:[/yellow]")
        key = Prompt.ask("API key", password=True)
        
        if self.ui.confirm("Save API key to config?"):
            self.config.api_key = key
            self.config.save(self.config_dir / 'config.toml')
        
        return key
    
    def run(self) -> None:
        """Run the chat application."""
        # Handle --save-config flag
        if self.args.get('--save-config'):
            self.config.save(self.config_dir / 'config.toml')
            self.console.print(f"[green]Config saved to {self.config_dir / 'config.toml'}[/green]")
            return
        
        # Load summaries and build context
        self.conversation.load_summaries()
        context = self.conversation.build_context(self.config.max_context_summaries)
        
        # Display welcome
        self.ui.display_welcome(
            len(self.conversation.summaries),
            min(len(self.conversation.summaries), self.config.max_context_summaries)
        )
        
        if self.verbose:
            self.console.print("[yellow]Verbose mode enabled[/yellow]\n")
        
        # Main chat loop
        self._chat_loop(context)
    
    def _chat_loop(self, initial_context: Optional[str]) -> None:
        """Main conversation loop."""
        try:
            while True:
                try:
                    user_input = self.ui.get_input()
                    
                    # Handle commands
                    if user_input.lower() == 'exit':
                        self._handle_exit()
                        break
                    elif user_input.lower() == 'config':
                        self.ui.display_config()
                        continue
                    elif user_input.lower() == 'history':
                        self.ui.display_history(self.conversation.messages)
                        continue
                    elif not user_input.strip():
                        continue
                    
                    # Add user message
                    self.conversation.add_message("user", user_input)
                    self.ui.display_message(Message("user", user_input))
                    
                    # Determine if we should use context
                    use_context = None
                    if initial_context:
                        msg_count = len(self.conversation.messages)
                        if msg_count < self.config.context_message_limit * 2:
                            use_context = initial_context
                    
                    # Generate response
                    final, original = self.claude.generate_two_step(
                        self.conversation.get_messages_for_api(),
                        use_context
                    )
                    
                    # Display response
                    if self.verbose:
                        self.ui.display_comparison(original, final)
                    else:
                        self.ui.display_message(Message("assistant", final))
                    
                    # Add to conversation
                    self.conversation.add_message("assistant", final)
                    
                except KeyboardInterrupt:
                    self.console.print("\n[yellow]Interrupted, type 'exit' to quit[/yellow]")
                    continue
                    
        except Exception as e:
            self.console.print(f"\n[red]Error: {e}[/red]")
            self._save_on_error()
    
    def _handle_exit(self) -> None:
        """Handle exit command."""
        if self.conversation.messages:
            summary = self.claude.generate_summary(
                self.conversation.get_messages_for_api()
            )
            save_path = self.conversation.save_conversation(summary)
            self.console.print(f"[green]Conversation saved to {save_path}[/green]")
    
    def _save_on_error(self) -> None:
        """Save conversation on error."""
        if self.conversation.messages:
            self.console.print("[yellow]Saving conversation before exit...[/yellow]")
            self.conversation.save_conversation()
    
    def __del__(self):
        """Cleanup on exit."""
        self.console.print("\n[bold green]Goodbye![/bold green]")


def main():
    """Entry point."""
    args = docopt(__doc__)
    app = ChatApplication(args)
    app.run()


if __name__ == "__main__":
    main()
