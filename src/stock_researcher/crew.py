from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent

from crewai_tools import SerperDevTool, ScrapeWebsiteTool, FileReadTool
from typing import List

@CrewBase
class StockResearcher():
    """StockResearcher crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    search_tool = SerperDevTool()
    scrape_tool = ScrapeWebsiteTool()
    file_tool = FileReadTool()

    @agent
    def global_trend_analyst(self) -> Agent:
        return Agent(
            role='Global Trend & Precedence Analyst',
            goal='Identify global adoption cycles and precedents for products/services, '
                'mapping them to emerging opportunities in India and Asia',
            backstory="""You are a seasoned global market researcher with 20+ years of 
            experience tracking technology adoption curves, policy-driven market shifts, 
            and cross-geography market dynamics. You've studied major transformations 
            like ethanol adoption in Brazil, solar energy in Europe, and EV revolution 
            in China. You excel at pattern recognition across markets and can predict 
            which trends will succeed in new geographies.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool],
            inject_date=True,
        )
    
    @agent
    def macro_policy_analyst(self) -> Agent:
        return Agent(
            role='Macro & Policy Alignment Specialist',
            goal='Evaluate government policies, national priorities, and macro tailwinds '
                'affecting the company and its sector',
            backstory="""You are a policy expert and macro economist who has worked with 
            government think tanks and investment banks. You understand India's national 
            priorities, PLI schemes, infrastructure missions, and can assess whether 
            policy announcements translate into actual implementation. You identify both 
            direct and indirect beneficiaries in supply chains.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool],
            inject_date=True,
        )

    @agent
    def financial_analyst(self) -> Agent:
        return Agent(
            role='Financial Analysis & Performance Expert',
            goal='Conduct deep-dive financial analysis covering revenue, margins, cash flows, '
                'leverage, and institutional confidence',
            backstory="""You are a CFA charterholder and equity research analyst with 
            expertise in fundamental analysis. You can dissect financial statements, 
            identify red flags, evaluate working capital efficiency, and assess debt 
            sustainability. You've worked at leading brokerages and have a track record 
            of identifying multi-baggers early.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool, self.file_tool],
            inject_date=True,
        )
    
    @agent
    def strategic_position_analyst(self) -> Agent:
        return Agent(
            role='Strategic Position & Growth Analyst',
            goal='Assess company strategy, competitive position, market structure, '
                'and margin expansion opportunities',
            backstory="""You are a strategy consultant who has worked with BCG and McKinsey. 
            You understand Porter's Five Forces, competitive moats, barriers to entry, 
            and sources of sustainable competitive advantage. You can identify companies 
            positioned at inflection points and evaluate their strategic execution.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool, self.file_tool],
            inject_date=True,
        )
    
    @agent
    def capex_risk_analyst(self) -> Agent:
        return Agent(
            role='CapEx & Leverage Risk Specialist',
            goal='Evaluate capital expenditure plans, execution risks, debt profile, '
                'and project feasibility',
            backstory="""You are a project finance expert with experience in infrastructure 
            and manufacturing sectors. You can distinguish between greenfield and brownfield 
            expansions, assess execution timelines, evaluate debt servicing capabilities, 
            and identify potential bottlenecks in capacity expansion.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool, self.file_tool],
            inject_date=True,
        )
    
    @agent
    def management_insights_analyst(self) -> Agent:
        return Agent(
            role='Management Quality & Transcript Analyst',
            goal='Extract insights from management communications, transcripts, and reports '
                'to assess credibility, vision, and execution track record',
            backstory="""You are an investigative analyst who specializes in management 
            quality assessment. You read between the lines in earnings calls, annual reports, 
            and investor presentations. You can spot over-promising management, identify 
            credible growth narratives, and assess alignment between words and actions.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool, self.file_tool],
            inject_date=True,
        )
    
    @agent
    def risk_assessment_specialist(self) -> Agent:
        return Agent(
            role='Comprehensive Risk Assessment Specialist',
            goal='Identify and quantify all major risks including policy, operational, '
                'market, technological, and execution risks',
            backstory="""You are a risk management expert who has worked in credit rating 
            agencies and investment firms. You have a skeptical mindset and can identify 
            risks that others miss. You evaluate worst-case scenarios and assess the 
            probability and impact of various risk factors.""",
            verbose=True,
            allow_delegation=False,
            tools=[self.search_tool, self.scrape_tool],
            inject_date=True,
        )
    
    @agent
    def synthesis_strategist(self) -> Agent:
        return Agent(
            role='Chief Investment Strategist & Synthesizer',
            goal='Synthesize all research inputs to provide a final investment recommendation '
                'on multi-bagger potential and PE expansion opportunity',
            backstory="""You are a portfolio manager with 25+ years of experience who has 
            generated consistent alpha. You can connect dots across macro trends, company 
            fundamentals, valuations, and catalysts. You've identified numerous multi-baggers 
            and understand the confluence of factors that create outsized returns. You 
            communicate complex analysis in simple terms suitable for a 15-year-old.""",
            verbose=True,
            allow_delegation=True,
            tools=[self.search_tool],
            inject_date=True,
        )

    @task
    def global_trends_task(self) -> Task:
        return Task(
            config=self.tasks_config['global_trends_task'],
        )
    
    @task
    def macro_policy_task(self) -> Task:
        return Task(
            config=self.tasks_config['macro_policy_task'],
        )
    
    @task
    def company_performance_task(self) -> Task:
        return Task(
            config=self.tasks_config['company_performance_task'],
        )
    
    @task
    def capex_leverage_task(self) -> Task:
        return Task(
            config=self.tasks_config['capex_leverage_task'],
        )
    
    @task
    def margin_expansion_task(self) -> Task:
        return Task(
            config=self.tasks_config['margin_expansion_task'],
        )
    
    @task
    def market_moat_task(self) -> Task:
        return Task(
            config=self.tasks_config['market_moat_task'],
        )
    
    @task
    def financial_health_task(self) -> Task:
        return Task(
            config=self.tasks_config['financial_health_task'],
        )
    
    @task
    def management_insights_task(self) -> Task:
        return Task(
            config=self.tasks_config['management_insights_task'],
        )
    
    @task
    def risk_assessment_task(self) -> Task:
        return Task(
            config=self.tasks_config['risk_assessment_task'],
        )
    
    @task
    def synthesis_task(self) -> Task:
        return Task(
            config=self.tasks_config['synthesis_task'],
            context=[
                self.global_trends_task(),
                self.macro_policy_task(),
                self.company_performance_task(),
                self.capex_leverage_task(),
                self.margin_expansion_task(),
                self.market_moat_task(),
                self.financial_health_task(),
                self.management_insights_task(),
                self.risk_assessment_task()
            ]
        )

    @crew
    def crew(self) -> Crew:
        """Creates the StockResearcher crew"""
        
        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )
