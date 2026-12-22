import Link from "next/link";
import {
    ArrowRight,
    Boxes,
    Brain,
    Crosshair,
    GitBranch,
    Image as ImageIcon,
    Layers,
    Minimize2,
    Percent,
    ShieldCheck,
    SlidersHorizontal,
    Split,
    Terminal,
    TrendingUp,
    type LucideIcon,
} from "lucide-react";
import { CodeTabs } from "@/components/code-tabs";
import { GitHubIcon } from "@/components/icons";
import { InstallCommand } from "@/components/install-command";
import { asset, site } from "@/lib/docs";
import Classic from "@/content/snippets/classic.mdx";
import Autograd from "@/content/snippets/autograd.mdx";
import Cli from "@/content/snippets/cli.mdx";
import Vision from "@/content/snippets/vision.mdx";

type Feature = {
    icon: LucideIcon;
    title: string;
    crate: string;
    href: string;
    body: string;
};

const features: Feature[] = [
    {
        icon: TrendingUp,
        title: "Linear models",
        crate: "rubigo-linear",
        href: "/docs/linear/",
        body: "Least squares, ridge, lasso and elastic net, and multinomial logistic regression with a from-scratch L-BFGS.",
    },
    {
        icon: GitBranch,
        title: "Trees & ensembles",
        crate: "rubigo-trees",
        href: "/docs/trees/",
        body: "CART decision trees, parallel random forests with out-of-bag scores, and gradient boosting.",
    },
    {
        icon: Percent,
        title: "Naive Bayes",
        crate: "rubigo-bayes",
        href: "/docs/bayes/",
        body: "Gaussian, multinomial and Bernoulli naive Bayes, with incremental updates for streaming data.",
    },
    {
        icon: Crosshair,
        title: "Nearest neighbours",
        crate: "rubigo-neighbors",
        href: "/docs/neighbors/",
        body: "A k-d tree, k-NN classification and regression with any distance, and nearest centroid.",
    },
    {
        icon: Split,
        title: "Support vector machines",
        crate: "rubigo-svm",
        href: "/docs/svm/",
        body: "Kernel SVMs and ε-SVR solved with libsvm's SMO, and a liblinear-style linear SVM.",
    },
    {
        icon: Boxes,
        title: "Clustering",
        crate: "rubigo-clustering",
        href: "/docs/clustering/",
        body: "k-means++, DBSCAN, Gaussian mixtures fitted with EM, and agglomerative clustering.",
    },
    {
        icon: Minimize2,
        title: "Dimensionality reduction",
        crate: "rubigo-reduction",
        href: "/docs/reduction/",
        body: "PCA with whitening and a variance target, and Gaussian or sparse random projections.",
    },
    {
        icon: SlidersHorizontal,
        title: "Preprocessing",
        crate: "rubigo-preprocessing",
        href: "/docs/preprocessing/",
        body: "Four scalers, a normaliser, one-hot encoding, polynomial features and an imputer.",
    },
    {
        icon: Brain,
        title: "Autograd",
        crate: "rubigo-autograd",
        href: "/docs/autograd/",
        body: "N-dimensional tensors with reverse-mode differentiation, broadcasting, modules and optimizers.",
    },
    {
        icon: Layers,
        title: "CNN layers",
        crate: "rubigo-nn",
        href: "/docs/nn/",
        body: "Convolutions, batch norm, residual blocks and multi-threaded training, every gradient checked.",
    },
    {
        icon: ImageIcon,
        title: "Vision",
        crate: "rubigo-vision",
        href: "/docs/vision/",
        body: "JPEG, PNG and BMP decoders, CIFAR loaders and a pre-trained CNN that recognises animals.",
    },
    {
        icon: Terminal,
        title: "Command line",
        crate: "rubigo-cli",
        href: "/docs/cli/",
        body: "Rank every model on a CSV file, cluster it, or classify a photo, without writing any code.",
    },
];

const stats = [
    { value: "0", label: "dependencies" },
    { value: "0", label: "lines of unsafe" },
    { value: "35+", label: "models & transformers" },
    { value: "81%", label: "animal accuracy" },
];

export default function Home() {
    return (
        <main>
            {/* Hero */}
            <section className="relative overflow-hidden border-b-2 border-ink">
                <div className="bg-dots absolute inset-0" aria-hidden="true" />
                <div className="relative mx-auto grid max-w-7xl items-center gap-12 px-4 py-16 sm:px-6 lg:grid-cols-[1.2fr_1fr] lg:py-24">
                    <div>
                        <p className="inline-flex flex-wrap items-center gap-2 rounded-full border-2 border-ink bg-card px-3 py-1 font-mono text-xs">
                            v{site.version} · MIT licensed · Rust {site.rust}+
                        </p>
                        <h1 className="mt-6 text-5xl font-extrabold tracking-tight sm:text-7xl">
                            Rubigo<span className="text-rust">.</span>
                        </h1>
                        <p className="mt-5 max-w-xl text-xl leading-relaxed sm:text-2xl">
                            A machine-learning framework written from scratch in{" "}
                            <span className="font-semibold text-rust-dark">
                                pure Rust
                            </span>
                            , with zero dependencies.
                        </p>
                        <p className="mt-4 max-w-xl text-muted">
                            Classic algorithms in the spirit of scikit-learn,
                            and neural networks with autograd. Everything, from
                            the linear algebra to the JPEG decoder, is built on
                            the standard library alone. <em>Rubigo</em> is Latin
                            for rust.
                        </p>
                        <div className="mt-8 max-w-xl">
                            <InstallCommand
                                lines={[
                                    `git clone ${site.repo}`,
                                    "cd rubigo",
                                    "cargo run --release -- demo",
                                ]}
                            />
                        </div>
                        <div className="mt-8 flex flex-wrap gap-4">
                            <Link
                                href="/docs/"
                                className="inline-flex items-center gap-2 rounded-md border-2 border-ink bg-rust px-5 py-3 font-semibold text-paper shadow-block transition hover:-translate-y-0.5"
                            >
                                Get started <ArrowRight className="size-4" />
                            </Link>
                            <a
                                href={site.repo}
                                className="inline-flex items-center gap-2 rounded-md border-2 border-ink bg-card px-5 py-3 font-semibold shadow-block transition hover:-translate-y-0.5"
                            >
                                <GitHubIcon className="size-4" /> Star on GitHub
                            </a>
                        </div>
                    </div>
                    <div className="relative mx-auto grid size-72 place-items-center sm:size-96 lg:size-[26rem]">
                        <div
                            className="absolute inset-0 translate-x-3 translate-y-3 rounded-full bg-ink"
                            aria-hidden="true"
                        />
                        <div
                            className="absolute inset-0 rounded-full border-2 border-ink bg-sand"
                            aria-hidden="true"
                        />
                        <div
                            className="bg-dots-dark absolute inset-6 rounded-full"
                            aria-hidden="true"
                        />
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                            src={asset("/media/logo.svg")}
                            alt="The Rubigo logo: a white cube on a dark tile, with a small neural network along its inner edges"
                            width={360}
                            height={360}
                            className="relative w-48 drop-shadow-[6px_6px_0_rgba(32,28,25,0.15)] sm:w-60 lg:w-64"
                        />
                        <span className="absolute left-0 top-12 -rotate-6 rounded-md border-2 border-ink bg-card px-2.5 py-1 font-mono text-xs shadow-block sm:-left-4">
                            .fit(&amp;train)?
                        </span>
                        <span className="absolute bottom-14 right-0 rotate-3 rounded-md border-2 border-ink bg-rust px-2.5 py-1 font-mono text-xs text-paper shadow-block sm:-right-4">
                            .predict(x)
                        </span>
                    </div>
                </div>
            </section>

            {/* Stats */}
            <section className="border-b-2 border-ink bg-ink text-paper">
                <dl className="mx-auto grid max-w-7xl grid-cols-2 px-4 sm:px-6 md:grid-cols-4">
                    {stats.map((stat) => (
                        <div
                            key={stat.label}
                            className="flex flex-col-reverse border-paper/15 py-8 text-center md:border-l md:first:border-l-0"
                        >
                            <dt className="mt-1 text-sm text-paper/70">
                                {stat.label}
                            </dt>
                            <dd className="font-mono text-4xl font-bold text-rust-light">
                                {stat.value}
                            </dd>
                        </div>
                    ))}
                </dl>
            </section>

            {/* Features */}
            <section
                id="features"
                className="mx-auto max-w-7xl scroll-mt-16 px-4 py-20 sm:px-6"
            >
                <h2 className="text-3xl font-extrabold tracking-tight sm:text-4xl">
                    Thirteen crates, one pattern.
                </h2>
                <p className="mt-3 max-w-2xl text-muted">
                    Every algorithm is configured with chained hyperparameters,
                    checked, fitted, then used to predict. Use the umbrella{" "}
                    <code className="font-mono text-ink">rubigo</code> crate, or
                    pick only the families you need.
                </p>
                <div className="mt-10 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
                    {features.map((feature) => (
                        <Link
                            key={feature.title}
                            href={feature.href}
                            className="group rounded-xl border-2 border-ink bg-card p-6 shadow-block transition hover:-translate-y-1"
                        >
                            <div className="flex items-center gap-3">
                                <span className="grid size-10 place-items-center rounded-lg border-2 border-ink bg-sand">
                                    <feature.icon className="size-5 text-rust-dark" />
                                </span>
                                <div>
                                    <h3 className="font-bold group-hover:text-rust-dark">
                                        {feature.title}
                                    </h3>
                                    <p className="font-mono text-xs text-muted">
                                        {feature.crate}
                                    </p>
                                </div>
                            </div>
                            <p className="mt-4 text-sm leading-relaxed">
                                {feature.body}
                            </p>
                        </Link>
                    ))}
                </div>
            </section>

            {/* Code */}
            <section
                id="code"
                className="scroll-mt-16 border-y-2 border-ink bg-sand"
            >
                <div className="mx-auto grid max-w-7xl gap-12 px-4 py-20 sm:px-6 lg:grid-cols-[1fr_1.6fr]">
                    <div>
                        <h2 className="text-3xl font-extrabold tracking-tight sm:text-4xl">
                            Configure, fit, predict.
                        </h2>
                        <p className="mt-4 text-muted">
                            Hyperparameters live in their own type and are
                            validated before any work is done, so{" "}
                            <code className="font-mono text-ink">
                                Svc::params().c(-1.0)
                            </code>{" "}
                            is an error, not a silent mistake. A fitted model
                            never changes, and every model is reproducible from
                            its seed.
                        </p>
                        <ul className="mt-6 space-y-3 text-sm">
                            {[
                                "Pipelines keep preprocessing inside cross-validation, so no statistics leak.",
                                "Defaults follow scikit-learn, so results are comparable.",
                                "Parallel forests and training give identical results on any thread count.",
                            ].map((point) => (
                                <li key={point} className="flex gap-3">
                                    <ShieldCheck className="mt-0.5 size-4 shrink-0 text-rust-dark" />
                                    {point}
                                </li>
                            ))}
                        </ul>
                        <Link
                            href="/docs/quick-start/"
                            className="mt-8 inline-flex items-center gap-2 font-semibold text-rust-dark hover:underline"
                        >
                            Read the quick start{" "}
                            <ArrowRight className="size-4" />
                        </Link>
                    </div>
                    <div className="min-w-0">
                        <CodeTabs
                            tabs={[
                                { label: "Classic ML", content: <Classic /> },
                                { label: "Autograd", content: <Autograd /> },
                                { label: "CLI", content: <Cli /> },
                                { label: "Vision", content: <Vision /> },
                            ]}
                        />
                    </div>
                </div>
            </section>

            {/* Closing call to action */}
            <section className="mx-auto max-w-7xl px-4 py-20 text-center sm:px-6">
                <h2 className="text-3xl font-extrabold tracking-tight sm:text-4xl">
                    Clone it, fit it, read it.
                </h2>
                <p className="mx-auto mt-4 max-w-2xl text-muted">
                    No dependencies means nothing is hidden: every solver,
                    decoder and gradient is plain, readable Rust you can step
                    through.
                </p>
                <div className="mt-8 flex flex-wrap justify-center gap-4">
                    <Link
                        href="/docs/installation/"
                        className="inline-flex items-center gap-2 rounded-md border-2 border-ink bg-rust px-5 py-3 font-semibold text-paper shadow-block transition hover:-translate-y-0.5"
                    >
                        Install Rubigo <ArrowRight className="size-4" />
                    </Link>
                    <Link
                        href="/docs/architecture/"
                        className="inline-flex items-center gap-2 rounded-md border-2 border-ink bg-card px-5 py-3 font-semibold shadow-block transition hover:-translate-y-0.5"
                    >
                        How it works
                    </Link>
                </div>
            </section>
        </main>
    );
}
