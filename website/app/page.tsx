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
        body: "CART decision trees, parallel random forests with out-of-bag scores, gradient boosting, AdaBoost and isolation forests.",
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

const pattern = [
    {
        title: "Configure",
        href: "/docs/fit-predict/",
        body: "Hyperparameters are chained on their own type and validated before any work is done, so a negative C is an error, not a silent mistake.",
    },
    {
        title: "Fit",
        href: "/docs/pipelines/",
        body: "Fitting returns a model that never changes and is reproducible from its seed. Pipelines keep preprocessing inside cross-validation.",
    },
    {
        title: "Predict",
        href: "/docs/model-selection/",
        body: "Every model predicts the same way, so they are easy to swap and compare. Defaults follow scikit-learn.",
    },
];

const steps = [
    {
        title: "Install Rubigo",
        href: "/docs/installation/",
        body: `Clone the repository and build it with Rust ${site.rust} or newer.`,
    },
    {
        title: "Fit a first model",
        href: "/docs/quick-start/",
        body: "Load a dataset, train a model and score it in a few lines.",
    },
    {
        title: "Rank them all",
        href: "/docs/cli/",
        body: "Point the command line at a CSV file and compare every model on it.",
    },
    {
        title: "Read the source",
        href: "/docs/architecture/",
        body: "See how the crates fit together. Every solver is plain, readable Rust.",
    },
];

function SectionHeading({
    title,
    children,
}: {
    title: string;
    children: React.ReactNode;
}) {
    return (
        <div className="mx-auto mb-10 max-w-2xl text-center">
            <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">
                {title}
            </h2>
            <p className="mt-3 text-lg text-soft">{children}</p>
        </div>
    );
}

function Index({ value }: { value: number }) {
    return (
        <span
            className="grid size-7 place-items-center rounded-lg bg-chip text-sm font-bold"
            aria-hidden="true"
        >
            {value}
        </span>
    );
}

export default function Home() {
    return (
        <main className="mx-auto max-w-6xl space-y-24 px-4 pb-24 pt-12 sm:px-6 lg:pt-20">
            {/* Hero */}
            <section className="grid items-center gap-12 lg:grid-cols-[1fr_1.1fr]">
                <div>
                    <p className="text-sm font-semibold text-muted">
                        Machine learning in pure Rust
                    </p>
                    <h1 className="mt-4 text-4xl font-bold leading-[1.08] tracking-tight sm:text-5xl">
                        Classic ML and neural networks,{" "}
                        <span className="block text-muted">
                            zero dependencies.
                        </span>
                    </h1>
                    <p className="mt-5 max-w-xl text-lg leading-relaxed text-soft">
                        Classic algorithms in the spirit of scikit-learn, and
                        neural networks with autograd. Everything, from the
                        linear algebra to the JPEG decoder, is built on the
                        standard library alone.
                    </p>
                    <div className="mt-7 flex flex-wrap gap-3">
                        <Link href="/docs/" className="btn btn-primary">
                            Get started <ArrowRight className="size-4" />
                        </Link>
                        <a href={site.repo} className="btn btn-alt">
                            <GitHubIcon className="size-4" /> Star on GitHub
                        </a>
                    </div>
                    <p className="mt-4 text-sm text-muted">
                        v{site.version} · MIT licensed · Rust {site.rust}+ ·{" "}
                        <em>Rubigo</em> is Latin for rust
                    </p>
                </div>
                <div className="min-w-0 space-y-8">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                        src={asset("/media/banner.svg")}
                        alt="Rubigo: machine learning in pure Rust"
                        width={1280}
                        height={360}
                        className="h-auto w-full rounded-2xl shadow-window ring-1 ring-line sm:-rotate-[1.5deg]"
                    />
                    <InstallCommand
                        lines={[
                            `git clone ${site.repo}`,
                            "cd rubigo",
                            "cargo run --release -- demo",
                        ]}
                    />
                </div>
            </section>

            {/* Stats */}
            <dl className="panel grid grid-cols-2 md:grid-cols-4">
                {stats.map((stat) => (
                    <div
                        key={stat.label}
                        className="flex flex-col-reverse border-line py-7 text-center md:border-l md:first:border-l-0"
                    >
                        <dt className="mt-1 text-sm text-muted">
                            {stat.label}
                        </dt>
                        <dd className="text-4xl font-bold tracking-tight">
                            {stat.value}
                        </dd>
                    </div>
                ))}
            </dl>

            {/* The pattern */}
            <section>
                <SectionHeading title="How it works">
                    Every algorithm follows the same three steps.
                </SectionHeading>
                <div className="grid gap-4 md:grid-cols-3">
                    {pattern.map((step, i) => (
                        <Link
                            key={step.title}
                            href={step.href}
                            className="panel p-6"
                        >
                            <Index value={i + 1} />
                            <h3 className="mt-3.5 font-semibold">
                                {step.title}
                            </h3>
                            <p className="mt-1.5 text-[0.95rem] leading-relaxed text-soft">
                                {step.body}
                            </p>
                        </Link>
                    ))}
                </div>
            </section>

            {/* Features */}
            <section id="features">
                <SectionHeading title="What you get">
                    Use the umbrella{" "}
                    <code className="font-mono text-[0.9em] text-ink">
                        rubigo
                    </code>{" "}
                    crate, or pick only the families you need.
                </SectionHeading>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    {features.map((feature) => (
                        <Link
                            key={feature.title}
                            href={feature.href}
                            className="panel p-6"
                        >
                            <span className="grid size-10 place-items-center rounded-[0.65rem] bg-chip">
                                <feature.icon className="size-5" />
                            </span>
                            <h3 className="mt-3.5 font-semibold">
                                {feature.title}
                            </h3>
                            <p className="font-mono text-xs text-muted">
                                {feature.crate}
                            </p>
                            <p className="mt-2 text-[0.95rem] leading-relaxed text-soft">
                                {feature.body}
                            </p>
                        </Link>
                    ))}
                </div>
            </section>

            {/* Code */}
            <section id="code">
                <SectionHeading title="Configure, fit, predict">
                    The same few calls, from a linear model to a neural
                    network.
                </SectionHeading>
                <div className="mx-auto max-w-4xl">
                    <CodeTabs
                        tabs={[
                            { label: "Classic ML", content: <Classic /> },
                            { label: "Autograd", content: <Autograd /> },
                            { label: "CLI", content: <Cli /> },
                            { label: "Vision", content: <Vision /> },
                        ]}
                    />
                </div>
            </section>

            {/* Getting started */}
            <section>
                <SectionHeading title="Getting started">
                    From a clone to a ranked list of models in a few minutes.
                </SectionHeading>
                <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                    {steps.map((step, i) => (
                        <li key={step.title} className="grid">
                            <Link href={step.href} className="panel p-5">
                                <Index value={i + 1} />
                                <h3 className="mt-3.5 font-semibold">
                                    {step.title}
                                </h3>
                                <p className="mt-1.5 text-[0.95rem] leading-relaxed text-soft">
                                    {step.body}
                                </p>
                            </Link>
                        </li>
                    ))}
                </ol>
                <div className="mt-10 flex flex-wrap justify-center gap-3">
                    <Link
                        href="/docs/installation/"
                        className="btn btn-primary"
                    >
                        Install Rubigo <ArrowRight className="size-4" />
                    </Link>
                    <Link href="/docs/" className="btn btn-alt">
                        Read the docs
                    </Link>
                </div>
            </section>
        </main>
    );
}
