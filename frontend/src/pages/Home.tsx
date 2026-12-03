import { useCallback, useEffect, useRef, useState } from "react";
import { motion, useReducedMotion, useScroll, useSpring, useTransform } from "framer-motion";
import { Link } from "wouter";
import GradientWaves from "@/components/GradientWaves";
import { Layout } from "@/components/layout";
import { EASE, Magnetic, Reveal } from "@/components/motion";
import { fetchStatus, ModelStatus, TISSUES } from "@/features/lesion";
import { useDark } from "@/hooks/use-dark";

const HEADLINE = ["Glioma segmentation", "you can inspect", "slice by slice"];

const STEPS = [
  ["Add the study", "Drop the FLAIR, T1, T1ce and T2 volumes of one patient. They stay in your browser while you preview them."],
  ["Run the analysis", "The model reads the brain from three viewing planes and combines the answers."],
  ["Read the result", "Scroll the scan with the predicted tumor on it, check the warnings, then download the mask and measurements."],
] as const;

const OUTPUTS = [
  ["Tumor mask", "Three tissues, each shown or hidden on the scan and downloadable as NIfTI."],
  ["Measurements", "Volume and extent of the whole tumor, tumor core and enhancing tumor."],
  ["Input checks", "Warnings when a study looks unlike the training data."],
  ["Grad-CAM++", "A heatmap of what raised the tumor score on one slice."],
] as const;

/** Headline and waves leave the screen at different speeds. */
function Hero() {
  const dark = useDark();
  const still = useReducedMotion();
  const { scrollY } = useScroll();
  const scroll = useSpring(scrollY, { stiffness: 90, damping: 22, mass: 0.5 });
  const textY = useTransform(scroll, [0, 700], [0, still ? 0 : -140]);
  const textFade = useTransform(scroll, [0, 520], [1, still ? 1 : 0]);
  const waveY = useTransform(scroll, [0, 800], [0, still ? 0 : 220]);
  const waveScale = useTransform(scroll, [0, 800], [1, still ? 1 : 1.18]);
  return (
    <section className="relative isolate flex min-h-[40rem] flex-col overflow-hidden sm:min-h-[calc(100vh-3.5rem)]">
      <motion.div aria-hidden style={{ y: waveY, scale: waveScale }} className="absolute -inset-x-[30%] bottom-0 -z-10 h-[34%] origin-bottom sm:h-[58%]">
        <motion.div initial={{ opacity: 0, y: 60 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 1.4, delay: 0.2, ease: EASE }}
          className="size-full [mask-image:linear-gradient(to_bottom,transparent,black_30%,black_72%,transparent)]">
          <GradientWaves lightMode={!dark} horizonColor={dark ? "#2747d6" : "#3552d8"} waveColor={dark ? "#16205a" : "#7d98ff"}
            crestColor={dark ? "#8aa2ff" : "#c9d4ff"} speed={0.3} amplitude={2.2} fogDepth={45} zoom={1.15} grain={0.08} quality="low" dpr={1.25}
            parallaxStrength={0.7} mouseStrength={0.7} />
        </motion.div>
      </motion.div>
      <motion.div style={{ y: textY, opacity: textFade }} className="mx-auto w-full max-w-[1080px] px-4 pt-16 sm:px-6 sm:pt-24">
        <h1 className="text-4xl font-bold leading-[1.04] tracking-tight sm:text-7xl">
          {HEADLINE.map((line, index) => (
            <span key={line} className="block overflow-hidden pb-[0.08em]">
              <motion.span className="block" initial={{ y: "105%" }} animate={{ y: 0 }} transition={{ duration: 0.9, delay: 0.1 + index * 0.1, ease: EASE }}>{line}{" "}</motion.span>
            </span>
          ))}
        </h1>
        <motion.div initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, delay: 0.5, ease: EASE }}>
          <p className="mt-5 max-w-xl text-lg text-muted-foreground">Upload four MRI sequences, see the predicted tumor on the scan and take the measurements with you. For research use only.</p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Magnetic><Link href="/review" className="button-primary !min-h-12 px-7">Analyze a study</Link></Magnetic>
            <Magnetic><Link href="/review?sample=first" className="button-secondary !min-h-12 px-7">Open a sample study</Link></Magnetic>
          </div>
        </motion.div>
      </motion.div>
    </section>
  );
}

/** The three steps are a sequence, so a line draws across them as the reader scrolls. */
function Steps() {
  const section = useRef<HTMLElement>(null);
  const { scrollYProgress } = useScroll({ target: section, offset: ["start 0.9", "center 0.45"] });
  const drawn = useSpring(scrollYProgress, { stiffness: 80, damping: 24 });
  return (
    <section ref={section} aria-labelledby="how-heading" className="relative py-20 sm:py-28">
      <Reveal><h2 id="how-heading" className="text-3xl font-bold tracking-tight sm:text-4xl">How a review works</h2></Reveal>
      <div aria-hidden className="mt-10 h-0.5 bg-border"><motion.div style={{ scaleX: drawn }} className="h-full origin-left bg-primary" /></div>
      <ol className="mt-6 grid gap-4 md:grid-cols-3">
        {STEPS.map(([title, text], index) => (
          <li key={title}>
            <Reveal delay={index * 0.12} className="h-full">
              <div className="panel panel-glide h-full p-6">
                <h3 className="text-lg font-bold">{index + 1}. {title}</h3>
                <p className="mt-2 text-muted-foreground">{text}</p>
              </div>
            </Reveal>
          </li>
        ))}
      </ol>
    </section>
  );
}

export default function Home() {
  const [status, setStatus] = useState<ModelStatus>("checking");
  const refresh = useCallback(() => { setStatus("checking"); void fetchStatus().then(setStatus); }, []);
  useEffect(refresh, [refresh]);

  return (
    <Layout status={status} onRefresh={refresh}>
      <Hero />
      <div className="mx-auto w-full max-w-[1080px] px-4 sm:px-6">
        <Steps />

        <section aria-labelledby="outputs-heading" className="grid gap-8 border-t py-20 sm:py-28 md:grid-cols-[1fr_2fr]">
          <div className="self-start md:sticky md:top-24">
            <h2 id="outputs-heading" className="text-3xl font-bold tracking-tight sm:text-4xl">What you get</h2>
            <ul className="mt-6 space-y-3 text-sm">
              {TISSUES.map(({ label, name, rgb }) => <li key={label} className="flex items-center gap-3"><span aria-hidden className="size-3 rounded-sm" style={{ background: `rgb(${rgb})`, boxShadow: `0 0 12px rgb(${rgb})` }} />{name}</li>)}
            </ul>
          </div>
          <dl className="flex flex-col gap-4">
            {OUTPUTS.map(([term, text], index) => (
              <Reveal key={term} delay={index * 0.06}>
                <div className="panel panel-glide grid gap-1 p-6 sm:grid-cols-[10rem_1fr]"><dt className="font-bold">{term}</dt><dd className="text-muted-foreground">{text}</dd></div>
              </Reveal>
            ))}
          </dl>
        </section>

        <Reveal>
          <section className="panel flex flex-col items-center gap-6 px-6 py-16 text-center">
            <h2 className="max-w-lg text-balance text-3xl font-bold tracking-tight">Try it on a study the model has not seen</h2>
            <Magnetic><Link href="/review?sample=first" className="button-primary !min-h-12 px-7">Open a sample study</Link></Magnetic>
          </section>
        </Reveal>

        <footer className="mt-16 flex flex-wrap justify-between gap-4 border-t py-8 text-[13px] text-muted-foreground">
          <p className="max-w-prose">Trained on BraTS 2021 glioma studies. It has not been validated for clinical use and cannot rule out a tumor.</p>
          <Link href="/model" className="link">See how well the model does</Link>
        </footer>
      </div>
    </Layout>
  );
}
