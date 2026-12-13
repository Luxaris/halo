import { Ch00Submit } from "@/components/chapters/Ch00Submit";
import { Ch01Platforms } from "@/components/chapters/Ch01Platforms";
import { Ch02Limitations } from "@/components/chapters/Ch02Limitations";
import { Ch03WhiteCircle } from "@/components/chapters/Ch03WhiteCircle";
import { Ch04Preregistration } from "@/components/chapters/Ch04Preregistration";
import { Ch05Training } from "@/components/chapters/Ch05Training";
import { Ch06Test } from "@/components/chapters/Ch06Test";
import { Ch07Attacks } from "@/components/chapters/Ch07Attacks";
import { Ch08Leaderboard } from "@/components/chapters/Ch08Leaderboard";
import { Ch09Demo } from "@/components/chapters/Ch09Demo";
import { Ch10Benchmark } from "@/components/chapters/Ch10Benchmark";
import { Ch11Problem } from "@/components/chapters/Ch11Problem";
import { BeforeAfter } from "@/components/charts/BeforeAfter";
import { Ch12Title } from "@/components/chapters/Ch12Title";
import { Footer } from "@/components/Footer";
import { SiteHeader } from "@/components/SiteHeader";
import { SubmissionCard } from "@/components/SubmissionCard";
import { Explainer } from "@/components/motion/Explainer";

/** The one route: a long article whose chapters count down from turn 12 to submit() (PLAN.md 3). */
export function App() {
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to the article
      </a>
      <SiteHeader />
      <main id="main" className="page">
        <article>
          <Ch12Title />
          <BeforeAfter />
          <div id="explainer">
            <Explainer
              heading={
                <>
                  <p className="kicker">Explainer · silent</p>
                  <h2>The idea, from three suns to a benchmark</h2>
                </>
              }
              onSkip={() =>
                document.getElementById("leaderboard")?.scrollIntoView({ behavior: "smooth" })
              }
            />
          </div>
          <section className="chapter submission" aria-label="Submission">
            <SubmissionCard />
          </section>
          <Ch11Problem />
          <Ch10Benchmark />
          <Ch09Demo />
          <Ch08Leaderboard />
          <Ch07Attacks />
          <Ch06Test />
          <Ch05Training />
          <Ch04Preregistration />
          <Ch03WhiteCircle />
          <Ch02Limitations />
          <Ch01Platforms />
          <Ch00Submit />
        </article>
      </main>
      <Footer />
    </>
  );
}
