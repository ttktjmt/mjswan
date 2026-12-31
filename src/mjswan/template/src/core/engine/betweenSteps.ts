/**
 * What an operator asks of the simulation by hand, a reset or an event, run between control
 * steps: in the order asked, one at a time, and never beside a step or a command update.
 *
 * While the loop runs, the next step's start runs it (`drain`). While paused it runs at once,
 * or once the step a pause cut short has returned. Either way a step waits for what has
 * started, so it reads the state the whole of it wrote.
 *
 * `drain` never waits for a step, since a step waits for it.
 */

export interface BetweenStepsHooks {
  paused(): boolean;
  /** The control step under way, resolved once it has returned, or null (`ControlStep.underWay`). */
  stepUnderWay(): Promise<void> | null;
  /** Resolves once the command updates under way have written the simulation. */
  settled(): Promise<void>;
}

type Kind = 'reset' | 'event';

export class BetweenSteps {
  private queue: Array<{ kind: Kind; work: () => Promise<void> }> = [];
  /** The run through the queue; null when nothing is under way. */
  private running: Promise<void> | null = null;

  constructor(private readonly hooks: BetweenStepsHooks) {}

  /** Ask for `work`. A reset takes the place of one still waiting, which it would write over. */
  request(kind: Kind, work: () => Promise<void>): void {
    if (kind === 'reset') this.cancelResets();
    this.queue.push({ kind, work });
    this.flush();
  }

  /** Drop the resets still waiting, as one that landed another way does; whether there was one. */
  cancelResets(): boolean {
    const waiting = this.queue.length;
    this.queue = this.queue.filter(({ kind }) => kind !== 'reset');
    return this.queue.length < waiting;
  }

  /** While paused, run what was asked for as soon as no step is under way. */
  flush(): void {
    if (this.queue.length > 0 && this.hooks.paused()) void this.runWhenIdle();
  }

  private async runWhenIdle(): Promise<void> {
    await this.hooks.stepUnderWay();
    // Play may have come meanwhile, and the next step then runs it.
    if (this.hooks.paused()) await this.drain();
  }

  /** Run all that was asked for; resolves once none of it is waiting or under way. */
  drain(): Promise<void> {
    if (!this.running && this.queue.length > 0) this.running = this.run();
    return this.landed();
  }

  /** Resolves once what is under way, if anything is, has landed. */
  landed(): Promise<void> {
    return this.running ?? Promise.resolve();
  }

  /** Forget what has not started: its policy or model is going. */
  clear(): void {
    this.queue = [];
  }

  private async run(): Promise<void> {
    try {
      while (this.queue.length > 0) {
        await this.hooks.settled();
        const next = this.queue.shift();
        try {
          await next?.work();
        } catch (error) {
          console.warn(`[BetweenSteps] a requested ${next?.kind} failed:`, error);
        }
      }
    } finally {
      this.running = null;
    }
  }
}
