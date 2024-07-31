## Spark

### Architecture and Core Concepts

#### Apache Spark vs. Hadoop MapReduce:

Apache Spark is an open source, multi-language engine for distributed data processing.

- Hadoop MapReduce relies on data being written to disk between the map and reduce stages
- Spark is capable of in-memory processing, leading to a significant advantage
- Spark's DAG scheduler allows for more efficient execution of workflows compared to the linear sequence of MapReduce stages
- Spark provides a rich set of high-level APIs (Java, Scala, Python, R), making it easier to implement complex data processing tasks

#### Spark Architecture

Spark is based on a master-slave architecture with replication for fault-tolerance.
The Driver node manages the SparkSession (or SparkContext in earlier versions), which establishes the connection to the Spark cluster.
The driver program coordinates the execution of the tasks on the executors and the Spark application is composed of tasks executed on these executors.
Spark can run on different cluster managers, such as YARN, Apache Mesos or Kubernetes.

[[/images/spark_architecture.png|Spark Architecture]]


#### Data Locality

Data locality refers to the principle of moving computation close to where data resides, rather than moving data to where computation occurs.
In distributed systems this is crucial for performance optimization, as it minimizes network I/O, which can be a major bottleneck.


#### RDD vs. DataFrame

RDD stands for "resilient distributed dataset".
RDDs are lower-level (DataFrames are built based on RDDs) and schemaless, whereas DataFrames require a schema.
DataFrames offer better optimization due to the Catalyst optimizer, making them more efficient for most operations.
Also, DataFrames can be queried using SQL.

The Catalyst optimizer is a key component of Spark SQL that automatically optimizes query execution plans.


#### Lazy Evaluation in Spark

There are two types of operations in Spark: Transformations (lazy) and Actions (eager).
Lazy evaluation helps optimize the execution plan, as Spark can group transformations and optimize them before execution.
It can also minimize data shuffling by combining operations where possible.


#### Data Shuffling

Shuffling in Spark refers to the process of redistributing data across different nodes and partitions.
It occurs when Spark needs to redistribute data to perform operations such as joins, aggregations, and repartitions.
Shuffling involves moving data between executors (which may be in the same or different JVM's or nodes), which can be expensive as it involves disk I/O and network I/O.

To optimize Spark jobs, it's crucial to minimize the amount of shuffling required.
Techniques involve reducing the number of partitions, using efficient join strategies (such as broadcast joins, or salting), and avoiding unnecessary transformations.

Shuffling works as follows:
1. **Map phase:** Data is split based on keys, each executor writes the data to local disk in a temp file. Each file corresponds to a partition.
2. **Shuffle write:** Intermediate data is written to disk, by collecting data for each partition from each node and writing to the respective temp file.
3. **Shuffle read:** During the reduce phase, data is read from temp files and brought together based on partitioning.
4. **Reduce phase:** Data is processed, typically involving aggregations or sorting.


#### Caching and Persisting DataFrames

**Caching:**
Stores the DataFrame in memory for fast access.
It's useful when reusing a DataFrame multiple times in a Spark job, as it avoids recomputation.

`df.cache()` is equivalent to `df.persist(StorageLevel.MEMORY_ONLY)`.

**Persisting:**
More flexible than caching, as it allows for different storage levels, such as MEMORY_ONLY, MEMORY_AND_DISK, DISK_ONLY.

**Unpersist** releases the cached data from memory: `df.unpersist()`


### Pipeline Design and Implementation

#### Typical End-to-End Pipeline

- **Data Ingestion** from multiple sources
- **Data Cleaning and Transformation**
- **Data Enrichment** by joining ingested data with reference data from another source
- **Data Aggregation**
- **Machine Learning** using Spark MLlib, if desired
- **Data Storage** of the final processed and enriched data
- **Orchestration** can be handled via Apache Airflow


### Spark Job Optimizations

#### Best Practices

- **DataFrames over RDDs:** DataFrames benefit from Catalyst optimization
- **Caching and Persistence:** To avoid recomputation, if intermediate DataFrames are used multiple times
- **Optimize Join Strategies:** Use broadcast joins for small datasets, avoid shuffle operations by efficient partitioning and use sort-merge join over shuffle-hash join when possible
- **Reduce Shuffles:** Minimize number of shuffle operations by using narrow transformations, co-locating data, and optimizing partition sizes
- **Memory Management:** Fine-tune configurations, such as executor and driver memory, and ensure data fits in memory to avoid spilling to disk
- **Efficient File Formats:** Prefer columnar formats like Parquet, as they are more efficient for reading and writing
- **Optimize Resource Allocation:** Allocate resources appropriately, including the number of executors, executor cores, and executor memory, based on the workload
- **Data Partitioning** Utilize partitioning to manage large datasets and improve query performance. Note that too few partitions can cause data skew, while too many partitions can cause insufficient parallelism.

#### Handling Data Skew

Data skew occurs when certain keys in a dataset have a significantly higher frequency than others, causing an uneven distribution of data across partitions.
This can lead to inefficient processing, with some nodes being overloaded and others underutilized.

Strategies to handle data skew:

- **Salting:** When joining large tables with skewed keys, add a random number to the key to distribute the data more evenly across partitions and join on the salted key.
- **Custom Partitioning:** Create a custom partitioner that intelligently distributes data based on the distribution of the keys.
- **Broadcast Joins:** When one of the tables in a join is small enough to fit in memory, it can be broadcasted to all nodes to avoid shuffling the larger table.
- **Repartitioning:** Sometimes, repartitioning the DataFrame before an operation can help. For example, if a transformation causes data to concentrate in a few partitions, repartitioning by a different key can distribute the data more evenly.
- **Pre-Aggregating:** Depending on the situation, data may be pre-aggregated to reduce the volume that needs to be shuffled across the network.


#### Monitoring

- **Spark UI:** Provides real-time information about job execution, including stages, tasks, memory usage, data shuffling. It is useful for identifying bottlenecks, task distribution, and resource utilization. 
- **Ganglia and Grafana:** Can be integrated with Spark to provide detailed metrics about cluster health, including CPU, memory, and network usage. They help in identifying hardware bottlenecks and resource contention.
- **Custom Metrics:** Spark allows for implementation of custom metrics you want to track for your job (e.g. number of records processed, or time spent in specific transformations).
- **Log Analysis:** There are tools to aggregate and visualize logs to monitor for errors, warnings and performance issues.
- **Job Scheduling and Resource Management:** Use job scheduling tools like Apache Airflow to manage and monitor job executions and set up alerts for job failures or delays.
- **Cost Monitoring:** For cloud deployments, use cost monitoring tools to track resource usage and costs.


### Using PySpark for Machine Learning

#### Advantages

- **Scalability:** PySpark can handle large-scale data and distribute computation across a cluster, making it suitable for big data ML tasks
- **Unified API:** PySpark provides a unified API for data manipulation and ML
- **Integration with Big Data Ecosystem:** PySpark integrates well with Hadoop, Hive, HDFS and others
- **In-Memory Processing:** Speeds up iterative algorithms in ML


#### Limitations

- **Limited Model Library:** PySpark MLlib provides a range of algorithms, but is not as extensive as scikit-learn, Tensorflow or PyTorch
- **Less Flexibility:** MLlib doesn't support deep learning models or custom algorithms
- **Overhead of Distributed Computing:** For small to medium-sized datasets, the overhead of setting up and managing a Spark cluster may outweigh the benefits
- **Debugging and Development:** Debugging in a distributed environment can be challenging compared to single-node development

